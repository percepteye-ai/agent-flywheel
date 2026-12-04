"""The rollout's gateway, reached through a local relay that rides out a
control-plane restart.

Every model call a rollout makes goes to Mission Control's per-rollout gateway
(``RolloutRequest.llm_url``, exported to the agent as ``OPENAI_BASE_URL`` and
the rest). When Mission Control restarts -- a deploy -- the gateway is gone
for seconds, and every call in flight or made in that window fails: the edge
answers 502, the agent's model client raises, and the episode the agent was
in the middle of is lost (Mission Control, 2026-12-01: 46 episodes at one deploy, a
15-minute episode at the next). Nothing the agent did caused it.

So :meth:`RolloutRunner.run_one` hands the agent a LOCAL address
(:meth:`GatewayRelay.routed`) and this relay forwards each request to the real
gateway, unchanged. It retries ONLY what says Mission Control itself is not
there, for at most :data:`RESTART_WINDOW_S` and never past the rollout's own
deadline:

* the connection was refused, reset or closed before any response arrived;
* a 502 / 503 / 504 that is NOT Mission Control's own JSON answer (the edge's
  page while the backend is down). Mission Control's own refusals -- a model
  that failed (``upstream_unreachable``), a budget spent -- are relayed as
  they are: a real failure stays the agent's to see.

A response that has started is relayed as it streams and is never retried:
the agent has seen part of it.

Defaults on; ``PERCEPTEYE_GATEWAY_RELAY=0`` turns it off. A process whose
environment routes the gateway's host through a proxy keeps the direct
address (the relay does not speak to proxies), as it does when the relay
cannot start. Standard library only; one relay per serving process.
"""
from __future__ import annotations

import contextlib
import dataclasses
import http.client
import http.server
import json
import logging
import os
import secrets
import select
import socket
import socketserver
import ssl
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Iterator
from typing import Any

_log = logging.getLogger(__name__)

__all__ = [
    "RELAY_ENV",
    "RESTART_WINDOW_S",
    "GatewayRelay",
    "enabled",
    "shared_relay",
]

#: The kill switch: ``0`` / ``false`` / ``off`` keeps the direct address.
RELAY_ENV = "PERCEPTEYE_GATEWAY_RELAY"
#: How long a call is retried while Mission Control is not there. A restart
#: is seconds to a minute; three minutes covers a slow one.
RESTART_WINDOW_S = 180.0
#: The first wait between retries; doubled each time, at most :data:`_MAX_WAIT_S`.
_FIRST_WAIT_S = 0.5
_MAX_WAIT_S = 10.0
#: How long one connection attempt may take to open.
_CONNECT_TIMEOUT_S = 10.0
_RETRY_STATUSES = frozenset({502, 503, 504})
_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host",
})
_CHUNK = 64 * 1024
#: How long an agent's kept-alive connection may sit idle between requests
#: before the relay closes it -- the edge's own keep-alive (nginx's 75 s
#: default), which every agent client already copes with.
IDLE_KEEPALIVE_S = 75.0
#: How often a call in flight checks that the agent is still there.
_WATCH_S = 0.5


def enabled(env: Any = None) -> bool:
    """Whether rollouts reach the gateway through the relay (default on)."""
    raw = (os.environ if env is None else env).get(RELAY_ENV, "1")
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def _proxied(url: str) -> bool:
    """Whether this process's environment sends ``url``'s host through a
    proxy, which the relay does not speak."""
    parts = urllib.parse.urlsplit(url)
    proxies = urllib.request.getproxies()
    if not proxies.get(parts.scheme):
        return False
    return not urllib.request.proxy_bypass(parts.hostname or "")


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    relay: GatewayRelay

    def handle_error(self, request: Any, client_address: Any) -> None:
        """An agent that hung up first -- its own call timeout fired before a
        slow gateway answered -- leaves the relay writing to, or reading the
        next request from, a closed socket. Nobody is left to answer: one
        line, not socketserver's traceback per request (τ³ 2026-12-03, a log
        of BrokenPipe tracebacks read as an agent hang). Anything else keeps
        the default report."""
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            _log.info("gateway relay: the agent at %s closed its connection "
                      "before its answer was written (%s)",
                      client_address, type(exc).__name__)
            return
        super().handle_error(request, client_address)


class GatewayRelay:
    """One local relay: ``/r/<token>/<path>`` -> the routed gateway's
    ``<path>``. :meth:`routed` routes one rollout for its lifetime."""

    def __init__(self, *, restart_window_s: float = RESTART_WINDOW_S,
                 sleep: Any = time.sleep, clock: Any = time.time) -> None:
        self.restart_window_s = float(restart_window_s)
        self._sleep = sleep
        self._clock = clock
        self._routes: dict[str, tuple[str, float | None]] = {}
        self._lock = threading.Lock()
        self._server = _Server(("127.0.0.1", 0), _Handler)
        self._server.relay = self
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="agent-flywheel-gateway-relay",
            daemon=True)
        self._thread.start()

    @property
    def base(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def route(self, upstream: str, *, deadline_ts: float | None = None) -> str:
        """A local address forwarding to ``upstream`` until :meth:`drop`."""
        token = secrets.token_urlsafe(16)
        with self._lock:
            self._routes[token] = (upstream.rstrip("/"), deadline_ts)
        return f"{self.base}/r/{token}"

    def drop(self, url: str) -> None:
        token = url.rstrip("/").rsplit("/", 1)[-1]
        with self._lock:
            self._routes.pop(token, None)

    def lookup(self, token: str) -> tuple[str, float | None] | None:
        with self._lock:
            return self._routes.get(token)

    @contextlib.contextmanager
    def routed(self, rollout: Any) -> Iterator[Any]:
        """``rollout`` with its gateway reached through this relay, for the
        duration of the block. A rollout whose gateway this process reaches
        through a proxy is yielded as it is."""
        upstream = getattr(rollout, "llm_url", "") or ""
        if not upstream or _proxied(upstream):
            yield rollout
            return
        url = self.route(upstream, deadline_ts=getattr(rollout, "deadline_ts", None))
        try:
            yield dataclasses.replace(rollout, llm_url=url)
        finally:
            self.drop(url)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


_SHARED: GatewayRelay | None = None
_SHARED_LOCK = threading.Lock()


def shared_relay() -> GatewayRelay | None:
    """This process's relay, started on first use; ``None`` when switched
    off (:data:`RELAY_ENV`) or it could not start (the direct address is
    used, as before the relay existed)."""
    global _SHARED
    if not enabled():
        return None
    with _SHARED_LOCK:
        if _SHARED is None:
            try:
                _SHARED = GatewayRelay()
            except OSError:
                return None
        return _SHARED


def _absent(status: int, body: bytes, content_type: str) -> bool:
    """Whether a response says Mission Control itself is not there: a 502 /
    503 / 504 that is not its own JSON answer."""
    if status not in _RETRY_STATUSES:
        return False
    if "json" not in (content_type or "").lower():
        return True
    try:
        json.loads(body or b"null")
    except ValueError:
        return True
    return False


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server
    #: An idle kept-alive connection is closed after this (socketserver sets
    #: it on the agent's socket): one an agent never closes -- a model client
    #: per episode, never closed, in an in-process agent -- otherwise holds a
    #: descriptor and a thread here for the life of the process.
    timeout = IDLE_KEEPALIVE_S

    def log_message(self, *_args: Any) -> None:  # requests are not logged
        return

    def do_GET(self) -> None:
        self._relay()

    do_POST = do_PUT = do_PATCH = do_DELETE = do_GET

    def _request_body(self) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            out = bytearray()
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    self.rfile.readline()
                    return bytes(out)
                out += self.rfile.read(size)
                self.rfile.readline()
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _relay(self) -> None:
        relay = self.server.relay
        parts = urllib.parse.urlsplit(self.path)
        segments = parts.path.split("/", 3)  # "", "r", token, rest
        route = (relay.lookup(segments[2])
                 if len(segments) >= 3 and segments[1] == "r" else None)
        body = self._request_body()
        if route is None:
            self._answer(404, {"error": "relay_route_unknown",
                               "detail": "no rollout is routed at this address"})
            return
        upstream, deadline_ts = route
        target = urllib.parse.urlsplit(
            upstream + "/" + (segments[3] if len(segments) > 3 else ""))
        path = (target.path or "/") + (f"?{parts.query}" if parts.query else "")
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in _HOP_BY_HOP}
        headers["Host"] = target.netloc
        if body:
            headers["Content-Length"] = str(len(body))
        give_up_at = relay._clock() + relay.restart_window_s
        if deadline_ts is not None:
            give_up_at = min(give_up_at, float(deadline_ts))
        wait = _FIRST_WAIT_S
        last: tuple[int, bytes, str] | None = None
        while True:
            conn = None
            watch = None
            try:
                conn = _connection(target)
                watch = _Abandoned.watch(self.connection, conn)
                conn.request(self.command, path, body=body or None, headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                if conn is not None:
                    conn.close()
                if watch is not None and watch.stop():
                    return  # the agent hung up: nobody to answer
                last = (502, json.dumps({
                    "error": "gateway_unreachable",
                    "detail": f"the rollout's gateway did not answer: {exc!r}",
                }).encode(), "application/json")
            else:
                content_type = resp.getheader("Content-Type") or ""
                if resp.status in _RETRY_STATUSES:
                    try:
                        data = resp.read()
                    finally:
                        conn.close()
                        abandoned = watch.stop()
                    if abandoned:
                        return
                    if not _absent(resp.status, data, content_type):
                        self._send(resp.status, resp.getheaders(), data)
                        return
                    last = (resp.status, data, content_type)
                else:
                    try:
                        self._stream(resp)
                    finally:
                        conn.close()
                        watch.stop()
                    return
            if relay._clock() + wait > give_up_at:
                status, data, content_type = last
                self._send(status, [("Content-Type", content_type)], data)
                return
            relay._sleep(wait)
            wait = min(wait * 2, _MAX_WAIT_S)

    def _answer(self, status: int, payload: dict[str, Any]) -> None:
        self._send(status, [("Content-Type", "application/json")],
                   json.dumps(payload).encode())

    def _send(self, status: int, headers: list[tuple[str, str]], data: bytes) -> None:
        self.send_response(status)
        for k, v in headers:
            if k.lower() not in _HOP_BY_HOP and k.lower() != "content-length":
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _stream(self, resp: http.client.HTTPResponse) -> None:
        """Relay a response as it arrives: an event stream reaches the agent
        token by token, never buffered whole."""
        self.send_response(resp.status)
        length = resp.getheader("Content-Length")
        for k, v in resp.getheaders():
            if k.lower() not in _HOP_BY_HOP and k.lower() != "content-length":
                self.send_header(k, v)
        if length is not None:
            self.send_header("Content-Length", length)
        else:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while True:
            chunk = resp.read1(_CHUNK) if hasattr(resp, "read1") else resp.read(_CHUNK)
            if not chunk:
                break
            if length is None:
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            else:
                self.wfile.write(chunk)
            self.wfile.flush()
        if length is None:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()


class _Abandoned:
    """Ends a call in flight that nobody is waiting for any more.

    The relay waits on the gateway without a timeout (a generation takes as
    long as it takes; the agent's own client bounds the call). So when the
    agent hangs up first -- its call timeout fired, or its process was killed
    at the episode's end -- and the gateway never answers, the relay's thread
    sat on that answer forever, holding the agent's socket, the gateway's
    socket and a thread: a descriptor leak that grows by one hung call at a
    time until the process cannot open a file (tau3-po-agent, 2026-12-04:
    1,013 of 1,024 descriptors, then ``EMFILE`` on 96 episodes).

    While the call is in flight this watches the agent's socket; when the
    agent has hung up (it reads EOF or errors) it shuts the gateway's socket,
    which ends the relay's blocked read. A rollout that ends kills its agent,
    so that is a hang-up too."""

    def __init__(self, client: socket.socket, upstream: socket.socket) -> None:
        self._client = client
        self._upstream = upstream
        self._done = threading.Event()
        self.fired = False
        self._thread = threading.Thread(
            target=self._run, name="agent-flywheel-relay-watch", daemon=True)

    @classmethod
    def watch(cls, client: socket.socket,
              conn: http.client.HTTPConnection) -> _Abandoned:
        w = cls(client, conn.sock)
        w._thread.start()
        return w

    def _agent_gone(self) -> bool:
        try:
            readable, _, _ = select.select([self._client], [], [], _WATCH_S)
        except (OSError, ValueError):
            return True
        if not readable:
            return False
        try:
            # Nothing the agent sends mid-call is ours to read: EOF or an
            # error is a hang-up; anything else waits for the next request.
            return self._client.recv(1, socket.MSG_PEEK) == b""
        except BlockingIOError:
            return False
        except OSError:
            return True

    def _run(self) -> None:
        while not self._done.is_set():
            if self._agent_gone():
                if self._done.is_set():
                    return
                self.fired = True
                _log.info("gateway relay: ending a call whose agent hung up "
                          "before the gateway answered")
                with contextlib.suppress(OSError):
                    self._upstream.shutdown(socket.SHUT_RDWR)
                return

    def stop(self) -> bool:
        """Stops watching; whether the call was ended for nobody."""
        self._done.set()
        return self.fired


def _connection(target: urllib.parse.SplitResult) -> http.client.HTTPConnection:
    host = target.hostname or "localhost"
    if target.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, target.port or 443, timeout=_CONNECT_TIMEOUT_S,
            context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(
            host, target.port or 80, timeout=_CONNECT_TIMEOUT_S)
    conn.connect()
    # Connected: the answer may take as long as a generation does. The
    # agent's own client bounds the call; the relay does not cut it short.
    conn.sock.settimeout(None)
    return conn
