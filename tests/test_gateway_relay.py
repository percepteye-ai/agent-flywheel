"""A rollout's model calls ride out a Mission Control restart.

Mission Control, 2026-12-01: a backend deploy took the gateway down for seconds,
every agent call in flight got the edge's 502, and each episode was lost (46
at one deploy, a 15-minute episode at the next). The runner now hands the
agent a local relay address that forwards to the gateway and retries ONLY
what says Mission Control is not there, within the rollout's deadline.
"""
from __future__ import annotations

import http.server
import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from types import SimpleNamespace

import pytest

from agent_flywheel import gateway_relay as gr
from agent_flywheel.contract import RolloutRequest

pytestmark = pytest.mark.gateway_relay


class _Upstream:
    """A stand-in gateway: answers from ``script`` (a list of
    ``(status, content_type, body)``; the last repeats) and records hits."""

    def __init__(self, script, port=0):
        self.script, self.hits = list(script), []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n)
                outer.hits.append((self.path, body, dict(self.headers)))
                status, ctype, data = (outer.script.pop(0) if len(outer.script) > 1
                                       else outer.script[0])
                if status == "sse":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for piece in data:
                        self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    return
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/api/flywheel/v1/rollouts/rl_x"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


_OK = (200, "application/json", b'{"choices": []}')
_EDGE_502 = (502, "text/html", b"<html><h1>502 Bad Gateway</h1></html>")
_MC_502 = (502, "application/json", b'{"detail": {"error": "upstream_unreachable"}}')


def _post(url, body=b'{"model": "policy"}'):
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer rk"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@pytest.fixture
def relay():
    r = gr.GatewayRelay(restart_window_s=5.0)
    yield r
    r.close()


def test_a_call_reaches_the_gateway_unchanged(relay):
    up = _Upstream([_OK])
    try:
        url = relay.route(up.url)
        assert _post(url + "/chat/completions?x=1") == (200, b'{"choices": []}')
        path, body, headers = up.hits[0]
        assert path == "/api/flywheel/v1/rollouts/rl_x/chat/completions?x=1"
        assert body == b'{"model": "policy"}' and headers["Authorization"] == "Bearer rk"
        # The hosted-model route is the gateway's own suffix: relayed too.
        assert _post(url + "/hosted/openai/chat/completions")[0] == 200
        assert up.hits[1][0].endswith("/rl_x/hosted/openai/chat/completions")
    finally:
        up.close()


def test_the_edges_502_while_mission_control_restarts_is_retried(relay):
    """Mutation: relay the first answer whatever it is -> red (502)."""
    up = _Upstream([_EDGE_502, _EDGE_502, _OK])
    try:
        assert _post(relay.route(up.url) + "/chat/completions")[0] == 200
        assert len(up.hits) == 3
    finally:
        up.close()


def test_a_gateway_not_listening_yet_is_waited_for(relay):
    """The backend is down: connections are refused until it is back.
    Mutation: no retry on a refused connection -> red."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = relay.route(f"http://127.0.0.1:{port}/api/flywheel/v1/rollouts/rl_x")
    holder = {}

    def _back_up():
        time.sleep(1.0)
        holder["up"] = _Upstream([_OK], port=port)

    threading.Thread(target=_back_up).start()
    try:
        assert _post(url + "/chat/completions")[0] == 200
    finally:
        time.sleep(0.1)
        holder["up"].close()


def test_mission_controls_own_refusal_is_the_agents_to_see(relay):
    """A model that failed is a real failure, relayed at once. Mutation:
    retry every 502 -> red (three hits)."""
    up = _Upstream([_MC_502, _OK])
    try:
        status, body = _post(relay.route(up.url) + "/chat/completions")
        assert status == 502 and json.loads(body)["detail"]["error"] == "upstream_unreachable"
        assert len(up.hits) == 1
    finally:
        up.close()


def test_a_stream_reaches_the_agent_whole(relay):
    up = _Upstream([("sse", "", [b"data: a\n\n", b"data: b\n\n", b"data: [DONE]\n\n"])])
    try:
        status, body = _post(relay.route(up.url) + "/chat/completions")
        assert status == 200 and body == b"data: a\n\ndata: b\n\ndata: [DONE]\n\n"
    finally:
        up.close()


def test_the_retry_stops_at_the_window_and_at_the_rollouts_deadline():
    """Mutation: retry without a bound -> red (hangs)."""
    up = _Upstream([_EDGE_502])
    r = gr.GatewayRelay(restart_window_s=1.0)
    try:
        started = time.time()
        assert _post(r.route(up.url) + "/chat/completions")[0] == 502
        assert time.time() - started < 4
        hits = len(up.hits)
        assert _post(r.route(up.url, deadline_ts=time.time() - 1) + "/c")[0] == 502
        assert len(up.hits) == hits + 1          # past its deadline: one try
    finally:
        r.close()
        up.close()


def test_an_unknown_route_is_refused_by_name(relay):
    status, body = _post(relay.base + "/r/nope/chat/completions")
    assert status == 404 and json.loads(body)["error"] == "relay_route_unknown"


def _rollout(url):
    return RolloutRequest(rollout_id="rl_x", turn_input="hi", llm_url=url,
                          api_key="rk", artifacts_dir="/tmp", deadline_ts=time.time() + 60)


def test_run_one_hands_the_agent_the_relay_and_drops_the_route(monkeypatch):
    """THE seam every rollout runs through. Mutation: run the rollout on
    its own address -> red."""
    from agent_flywheel.runner import RolloutRunner

    seen = []
    fake = SimpleNamespace(_run_one=lambda r: seen.append(r.llm_url) or "out")
    monkeypatch.delenv(gr.RELAY_ENV, raising=False)
    assert RolloutRunner.run_one(fake, _rollout("http://mc.example/api/r/rl_x")) == "out"
    relay = gr.shared_relay()
    assert seen[0].startswith(relay.base + "/r/")
    assert relay.lookup(seen[0].rsplit("/", 1)[-1]) is None   # dropped after


def test_switched_off_or_behind_a_proxy_the_direct_address_is_used(monkeypatch):
    from agent_flywheel.runner import RolloutRunner

    seen = []
    fake = SimpleNamespace(_run_one=lambda r: seen.append(r.llm_url))
    monkeypatch.setenv(gr.RELAY_ENV, "0")
    RolloutRunner.run_one(fake, _rollout("http://mc.example/api/r/rl_x"))
    monkeypatch.delenv(gr.RELAY_ENV)
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.corp:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    RolloutRunner.run_one(fake, _rollout("https://mc.example/api/r/rl_x"))
    assert seen == ["http://mc.example/api/r/rl_x", "https://mc.example/api/r/rl_x"]


def test_an_agent_that_hangs_up_first_costs_one_line_not_a_traceback(relay, capfd, caplog):
    """The episode's own call timeout fires before a slow gateway answers;
    the relay then writes to a closed socket. One log line, no
    socketserver traceback (τ³ 2026-12-03: a log of BrokenPipe tracebacks
    read as an agent hang). Mutation: drop the except in ``do_GET`` -> red."""
    import logging
    import struct

    up = _Upstream([(200, "application/json", b"x" * 65536)])
    orig = up.server.RequestHandlerClass.do_POST

    def slow(handler):
        time.sleep(0.5)
        orig(handler)

    up.server.RequestHandlerClass.do_POST = slow
    # The stand-in gateway's own reset when the relay drops its side is not
    # what is under test: only the relay's report is.
    up.server.handle_error = lambda *a: None
    try:
        url = urllib.parse.urlsplit(relay.route(up.url) + "/chat/completions")
        caplog.set_level(logging.INFO, logger="agent_flywheel.gateway_relay")
        s = socket.create_connection((url.hostname, url.port))
        s.sendall(f"POST {url.path} HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{{}}".encode())
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()  # RST: the agent is gone
        time.sleep(1.5)
        err = capfd.readouterr().err
        assert "Traceback" not in err and "BrokenPipe" not in err, err
        # Reported in a line, not a traceback, by whichever side notices: the
        # hang-up watch ending the call ("agent hung up"; alone on Linux CI,
        # 2026-12-04) and/or the relay's write to the closed socket ("closed
        # its connection"; macOS logs both).
        said = [r.getMessage() for r in caplog.records
                if "closed its connection" in r.getMessage()
                or "agent hung up" in r.getMessage()]
        assert said, [r.getMessage() for r in caplog.records]
    finally:
        up.close()
