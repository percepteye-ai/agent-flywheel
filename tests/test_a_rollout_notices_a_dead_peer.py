"""A model call on a connection whose path died must fail in about a minute
and be retried, not wait out its client's read timeout.

τ³ 88e88dab, 2026-11-26: the agent host changed networks mid-run; 16 of 24
rollout children sat reading sockets bound to an address the host no longer
had, each until litellm's 6000 s read timeout. Episodes of 0.7-5 minutes ran
7-59 and were truncated. The rollout child now arms TCP keepalive on every
connection before the agent is imported (``agent_flywheel._dead_peer``)."""
from __future__ import annotations

import os
import pathlib
import socket
import time

import pytest

from agent_flywheel import RolloutRequest, _dead_peer
from agent_flywheel.runner import RolloutRunner

TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX child process")


class _NullTransport:
    def claim(self, n): return [], 1000
    def heartbeat(self, r, progress=None): return None
    def report(self, r, o): return {}
    def abandon(self, r, reason, detail=""): return None


@pytest.fixture
def listener(monkeypatch):
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH", TESTS_DIR + (os.pathsep + existing if existing else ""))
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    monkeypatch.setenv("FIXTURE_LISTEN_PORT", str(srv.getsockname()[1]))
    yield srv
    srv.close()


def _run(tmp_path) -> str:
    runner = RolloutRunner(
        "fixture_child_socket:build", transport=_NullTransport(),
        input_shape="text", artifacts_dir=str(tmp_path),
        isolation="subprocess", concurrency=1)
    out = runner.run_one(RolloutRequest(
        rollout_id="rl_ka_1", turn_input="go",
        llm_url="https://gw.example.invalid/llm/v1/rollouts/rl_ka_1",
        api_key="perk_x", artifacts_dir=str(tmp_path),
        deadline_ts=time.time() + 60))
    assert out.exclusion_reason is None, out.exclusion_detail
    return out.final_text


def test_the_agents_connections_in_a_rollout_child_carry_keepalive(tmp_path, listener):
    assert _run(tmp_path) == "keepalive"


def test_the_kill_switch_turns_it_off(tmp_path, listener, monkeypatch):
    monkeypatch.setenv(_dead_peer.KILL_SWITCH_ENV, "0")
    assert _run(tmp_path) == "no keepalive"


def test_the_probe_schedule_declares_a_dead_peer_within_two_minutes():
    sock = socket.socket()
    try:
        assert _dead_peer.enable_keepalive(sock)
        idle = getattr(socket, "TCP_KEEPIDLE", None) or socket.TCP_KEEPALIVE
        assert sock.getsockopt(socket.IPPROTO_TCP, idle) == _dead_peer._IDLE_S
        if hasattr(socket, "TCP_KEEPINTVL"):
            assert (sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL)
                    == _dead_peer._INTERVAL_S)
            assert sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT) == _dead_peer._COUNT
    finally:
        sock.close()
    assert _dead_peer._IDLE_S + _dead_peer._INTERVAL_S * _dead_peer._COUNT <= 120


def test_a_udp_socket_is_left_alone():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        assert not _dead_peer.enable_keepalive(sock)
    finally:
        sock.close()


def test_an_in_process_runner_arms_its_own_process(tmp_path, monkeypatch):
    """``isolation="inprocess"``: the agent's connections are this process's."""
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    monkeypatch.setattr(socket.socket, "connect_ex", socket.socket.connect_ex)
    monkeypatch.delattr(socket.socket, _dead_peer._ARMED_ATTR, raising=False)
    RolloutRunner(lambda task: "ok", transport=_NullTransport(),
                  input_shape="text", artifacts_dir=str(tmp_path),
                  isolation="inprocess", concurrency=1)
    assert getattr(socket.socket, _dead_peer._ARMED_ATTR, False)
