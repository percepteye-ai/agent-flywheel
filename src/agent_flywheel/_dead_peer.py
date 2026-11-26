"""A rollout's connections notice a dead peer in about a minute, not 100.

τ³ 88e88dab, 2026-11-26: the agent host's network changed twice mid-run
(04:33Z and 06:13Z). Every model call in flight was then blocked reading a
socket bound to an address the host no longer had. Nothing ever arrives on
such a socket and nothing ever errors, so each call waited for its client's
read timeout, which for litellm (tau2's client) is 6000 s, retried three
times. Episodes that took 0.7-5 minutes ran 7-59 and were truncated at the
rollout deadline, holding GPU groups open for the whole round.

The agent's model client is the customer's, so its timeouts are not ours to
set. Every client sits on the socket module, though, and TCP keepalive is
the transport's own answer: once a connection has been idle for
``_IDLE_S``, the kernel probes the peer. A live peer acknowledges at once,
however long it takes to answer (a slow model is not a dead one). An
unreachable peer fails ``_COUNT`` probes and the read raises, so the client
retries on a fresh connection that is bound to the address the host has now.

Python's sockets carry no keepalive by default. Node's HTTP stacks (undici's
fetch, any keep-alive ``http.Agent``) already enable it, so the Node SDK is
covered by its runtime.

Armed in the rollout child before the agent is imported (``child.main``),
so every connection the agent's clients open has it. ON by default;
``PERCEPTEYE_TCP_KEEPALIVE=0`` on the serving process turns it off: the
parent reads it (:func:`wanted`) and says so in the child's payload.
"""
from __future__ import annotations

import os
import socket

KILL_SWITCH_ENV = "PERCEPTEYE_TCP_KEEPALIVE"

#: Idle seconds before the first probe, seconds between probes, and probes
#: lost before the connection is declared dead: about 90 s in all.
_IDLE_S = 30
_INTERVAL_S = 10
_COUNT = 6

_ARMED_ATTR = "_percepteye_keepalive_armed"


def enable_keepalive(sock: socket.socket) -> bool:
    """Turn on keepalive for one TCP socket. False if it is not one, or the
    platform refused (never raised: a connection without it still works)."""
    try:
        if sock.type != socket.SOCK_STREAM or sock.family not in (
                socket.AF_INET, socket.AF_INET6):
            return False
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        # Linux names the idle time TCP_KEEPIDLE; macOS TCP_KEEPALIVE.
        idle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(
            socket, "TCP_KEEPALIVE", None)
        for option, value in ((idle, _IDLE_S),
                              (getattr(socket, "TCP_KEEPINTVL", None), _INTERVAL_S),
                              (getattr(socket, "TCP_KEEPCNT", None), _COUNT)):
            if option is not None:
                sock.setsockopt(socket.IPPROTO_TCP, option, value)
        return True
    except (OSError, ValueError):
        return False


def wanted(environ: "dict[str, str] | None" = None) -> bool:
    """Whether keepalive is on, read in the PARENT (the switch is in our
    namespace, which the child's environment never carries)."""
    env = os.environ if environ is None else environ
    return env.get(KILL_SWITCH_ENV, "").strip().lower() not in (
        "0", "false", "off", "no")


def arm() -> bool:
    """Give every TCP connection this process opens from now on keepalive.

    Patches ``socket.socket.connect`` / ``connect_ex``, through which the
    blocking clients (``socket.create_connection``: httpx, requests, urllib3)
    and asyncio's ``sock_connect`` all connect. Idempotent. Returns whether
    it is armed.
    """
    cls = socket.socket
    if getattr(cls, _ARMED_ATTR, False):
        return True
    connect, connect_ex = cls.connect, cls.connect_ex

    def _connect(self, address):  # type: ignore[no-untyped-def]
        enable_keepalive(self)
        return connect(self, address)

    def _connect_ex(self, address):  # type: ignore[no-untyped-def]
        enable_keepalive(self)
        return connect_ex(self, address)

    cls.connect = _connect  # type: ignore[method-assign]
    cls.connect_ex = _connect_ex  # type: ignore[method-assign]
    setattr(cls, _ARMED_ATTR, True)
    return True
