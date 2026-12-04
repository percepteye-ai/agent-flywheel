"""Every episode gives back every descriptor it took, however it ends.

tau3-po-agent, 2026-12-04 (SDK 0.6.1, concurrency 48, 35 h up): its serve
processes held 853 and 1,013 descriptors of a 1,024 limit, and then 96
episodes in 15 minutes died ``flywheel_crash: OSError: [Errno 24] Too many
open files``. Reproduced here: an agent killed while its model call waited
on a gateway that never answered left the relay holding the agent's socket,
the gateway's socket and a thread, for good -- the relay waits on the
gateway without a timeout and never noticed nobody was left to answer.

Raising the limit is not the fix: these episodes run the real runner (child
process, relay, kill) and the count must come back to where it started.
"""
from __future__ import annotations

import os
import pathlib
import socket
import subprocess
import sys
import threading
import time

import pytest

from agent_flywheel import RolloutRequest
from agent_flywheel import gateway_relay as gr
from agent_flywheel.runner import RolloutRunner
from agent_flywheel.transport import AttachTransport, process_gauges

TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)

pytestmark = pytest.mark.skipif(
    process_gauges().get("open_fds") is None,
    reason="this platform cannot count its open descriptors")


def _open_fds() -> int:
    return process_gauges()["open_fds"]


class _NullTransport:
    def claim(self, n): return [], 1000
    def heartbeat(self, r, progress=None): return None
    def report(self, r, o): return {}
    def abandon(self, r, reason, detail=""): return None


#: A gateway that accepts every call and never answers, in ITS OWN process:
#: only the runner's and the relay's descriptors are counted here.
_SILENT_GATEWAY = """
import socket, sys, threading
s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(256)
print(s.getsockname()[1], flush=True)
held = []
while True:
    c, _ = s.accept(); held.append(c)
"""


@pytest.fixture
def silent_gateway():
    proc = subprocess.Popen([sys.executable, "-c", _SILENT_GATEWAY],
                            stdout=subprocess.PIPE, text=True)
    try:
        port = int(proc.stdout.readline())
        yield f"http://127.0.0.1:{port}/llm/v1"
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()


@pytest.fixture(autouse=True)
def _child_can_import(monkeypatch):
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", TESTS_DIR + (os.pathsep + existing if existing else ""))
    monkeypatch.delenv(gr.RELAY_ENV, raising=False)
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.delenv(k, raising=False)


def _settled(baseline: int, *, within_s: float = 10.0) -> int:
    end = time.time() + within_s
    while True:
        now = _open_fds()
        if now <= baseline or time.time() > end:
            return now
        time.sleep(0.2)


def test_many_episodes_however_they_end_give_back_their_descriptors(
        tmp_path, silent_gateway):
    """Mutation: drop the relay's hang-up watch (``_Abandoned``) -> every
    hung-up episode keeps two descriptors and a thread: red."""
    def runner(entry: str) -> RolloutRunner:
        return RolloutRunner(
            "fixture_agent:" + entry, transport=_NullTransport(),
            input_shape="text", artifacts_dir=str(tmp_path),
            isolation="subprocess", concurrency=1, rollout_timeout_s=1.5)

    def episode(r: RolloutRunner, i: int):
        return r.run_one(RolloutRequest(
            rollout_id=f"rl_{i}", turn_input="go", llm_url=silent_gateway,
            api_key="perk_x", artifacts_dir=str(tmp_path),
            deadline_ts=time.time() + 600))

    kinds = {"build": None, "build_boom": "entrypoint_error",
             "build_slow": "deadline_exceeded",
             "build_hangs_on_the_gateway": "deadline_exceeded"}
    runners = {k: runner(k) for k in kinds}
    for r in runners.values():              # warm: the shared relay, imports
        episode(r, 0)
    baseline = _settled(_open_fds())
    threads = threading.active_count()
    for i in range(1, 7):
        for k, r in runners.items():
            out = episode(r, i)
            assert out.exclusion_reason == kinds[k], (k, out.exclusion_detail)
    after = _settled(baseline)
    assert after <= baseline, (
        f"{after - baseline} descriptors held after 24 episodes "
        f"(baseline {baseline}, now {after})")
    end = time.time() + 5
    while threading.active_count() > threads and time.time() < end:
        time.sleep(0.2)
    assert threading.active_count() <= threads


def test_a_call_whose_agent_hung_up_is_ended_at_the_relay(silent_gateway):
    """The relay alone: agents that give up on a gateway that never answers.
    Mutation: drop the hang-up watch -> red."""
    relay = gr.GatewayRelay()
    try:
        url = relay.route(silent_gateway)
        host, port = relay._server.server_address[:2]
        path = url.split("/", 3)[3]
        baseline = _open_fds()
        for _ in range(20):
            s = socket.create_connection((host, port))
            s.sendall((f"POST /{path}/chat/completions HTTP/1.1\r\nHost: x\r\n"
                       "Content-Length: 2\r\n\r\n{}").encode())
            time.sleep(0.05)
            s.close()                                  # the agent hangs up
        assert _settled(baseline) <= baseline
    finally:
        relay.close()


def test_every_beat_carries_the_descriptor_gauge(caplog):
    """The product sees it coming: each heartbeat states this process's open
    descriptors and limit, and the SDK warns near the limit. Mutation: send
    no ``process`` -> red."""
    sent = {}

    class _Client:
        def request(self, method, path, json_body=None, **kw):
            sent.update(json_body)
            return {"lease_expires_ts": time.time() + 60}

    tr = AttachTransport(_Client(), agent_id="a")
    tr.heartbeat(RolloutRequest(
        rollout_id="rl_1", turn_input="", llm_url="", api_key="k",
        artifacts_dir="/tmp", lease_token="t", deadline_ts=time.time() + 60))
    g = sent["process"]
    assert g["open_fds"] > 0 and g["threads"] >= 1
    if hasattr(os, "getuid"):
        assert g["fd_limit"] >= g["open_fds"]

    import agent_flywheel.transport as T
    with caplog.at_level("WARNING", logger=T.__name__):
        T._warn_if_descriptors_high({"open_fds": 900, "fd_limit": 1024, "threads": 50})
        T._warn_if_descriptors_high({"open_fds": 100, "fd_limit": 1024, "threads": 5})
    assert [r.getMessage() for r in caplog.records].__len__() == 1
    assert "900 open descriptors of its limit of 1024" in caplog.records[0].getMessage()
