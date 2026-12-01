"""A process that restarts hands back the rollouts it was running.

Lease tokens lived only in memory, so a runner killed mid-rollout left every
rollout it held CLAIMED -- unclaimable by anyone -- until each lease lapsed,
up to half an hour later; by then many were past their deadline and were
retired instead of run. Each claimed lease is now written down
(``$PERCEPTEYE_HOME/leases/<agent>/``, never under ``artifacts_dir``), and the
next start hands back what a dead process held, before it claims anything,
through the abandon route the control plane requeues from.

Mutation: skip the hand-back pass in ``serve_forever`` (or never write the
lease) -- red.
"""
from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
import warnings
from pathlib import Path

from agent_flywheel import RolloutRequest
from agent_flywheel.errors import LeaseLost, TransportError
from agent_flywheel.runner import RolloutRunner


def _leases(agent: str = "a") -> Path:
    return Path(os.environ["PERCEPTEYE_HOME"]) / "leases" / agent


def _req(tmp_path, rid: str, *, deadline_in: float = 120.0) -> RolloutRequest:
    return RolloutRequest(
        rollout_id=rid, turn_input="t", llm_url="https://gw.invalid/v1",
        api_key="k", artifacts_dir=str(tmp_path),
        deadline_ts=time.time() + deadline_in, lease_token=f"lt_{rid}",
    )


class _Plane:
    """A control plane that records the order of what it is asked."""

    agent_id = "a"

    def __init__(self, queue=(), *, abandon_errors=()) -> None:
        self.queue = list(queue)
        self.calls: list[tuple] = []
        self.abandon_errors = list(abandon_errors)

    def claim(self, n):
        self.calls.append(("claim",))
        batch, self.queue = self.queue[:1], self.queue[1:]
        return batch, 10

    def heartbeat(self, r, *, progress=None):
        return None

    def report(self, r, out):
        self.calls.append(("report", r.rollout_id))
        return {}

    def abandon(self, r, *, reason, detail=""):
        self.calls.append(("abandon", r.rollout_id, r.lease_token, reason))
        if self.abandon_errors:
            raise self.abandon_errors.pop(0)


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def _plant(rid: str, *, pid: int | None = None, deadline_in: float = 120.0,
           holder: str = "gone", host: str | None = None) -> Path:
    """A lease as a process that has since died wrote it."""
    import socket

    root = _leases()
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{rid}.json"
    path.write_text(json.dumps({
        "schema": "percepteye.lease/v1", "rollout_id": rid,
        "lease_token": f"lt_{rid}", "deadline_ts": time.time() + deadline_in,
        "host": host or socket.gethostname(),
        "pid": _dead_pid() if pid is None else pid, "holder": holder,
        "claimed_ts": time.time(),
    }))
    return path


def _serve(tmp_path, plane, n=1):
    runner = RolloutRunner(["true"], transport=plane, input_shape="text",
                           artifacts_dir=str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runner.serve_forever(max_rollouts=n)
    return runner


def test_a_killed_runner_s_rollout_is_handed_back_by_the_next_start(tmp_path):
    """End to end: a real process holds a real rollout and is SIGKILLed; the
    next runner over the same home gives it back, with its own lease token,
    before it claims anything."""
    stop = tmp_path / "stop"
    child = textwrap.dedent(f"""
        import time, warnings
        from agent_flywheel import RolloutRequest
        from agent_flywheel.runner import RolloutRunner

        class Plane:
            agent_id = "a"
            def __init__(self):
                self.queue = [RolloutRequest(
                    rollout_id="rl_held", turn_input="t",
                    llm_url="https://gw.invalid/v1", api_key="k",
                    artifacts_dir={str(tmp_path)!r},
                    deadline_ts=time.time() + 120, lease_token="lt_rl_held")]
            def claim(self, n):
                batch, self.queue = self.queue[:1], self.queue[1:]
                return batch, 10
            def heartbeat(self, r, *, progress=None):
                return None
            def report(self, r, out):
                return {{}}
            def abandon(self, r, *, reason, detail=""):
                return None

        warnings.simplefilter("ignore")
        RolloutRunner(
            ["sh", "-c", "while [ ! -e {stop} ]; do sleep 0.1; done"],
            transport=Plane(), input_shape="text",
            artifacts_dir={str(tmp_path)!r},
        ).serve_forever(max_rollouts=1)
    """)
    proc = subprocess.Popen([sys.executable, "-c", child], env=os.environ.copy())
    try:
        deadline = time.time() + 30
        while not list(_leases().glob("*.json")) and time.time() < deadline:
            assert proc.poll() is None, "the serving process exited early"
            time.sleep(0.05)
        held = list(_leases().glob("*.json"))
        assert held, "the serving process never wrote down the lease it held"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    finally:
        stop.touch()  # lets the orphaned agent command exit on its own
        if proc.poll() is None:
            proc.kill()

    plane = _Plane()
    _serve(tmp_path, plane, n=0)
    assert plane.calls[:1] == [("abandon", "rl_held", "lt_rl_held", "flywheel_crash")], (
        f"the restarted process did not hand back what the dead one held, "
        f"before claiming: {plane.calls}"
    )
    assert not list(_leases().glob("*.json")), "a handed-back lease was kept"


def test_the_lease_is_owner_only_and_gone_once_the_rollout_settles(tmp_path):
    seen: list[tuple[int, int, str]] = []

    class Watching(_Plane):
        def report(self, r, out):
            (path,) = list(_leases().glob("*.json"))
            seen.append((stat.S_IMODE(path.stat().st_mode),
                         stat.S_IMODE(path.parent.stat().st_mode),
                         path.read_text()))
            return super().report(r, out)

    plane = Watching([_req(tmp_path, "rl_1")])
    _serve(tmp_path, plane)
    assert len(seen) == 1, "the lease was not written down while the rollout ran"
    file_mode, dir_mode, text = seen[0]
    assert (file_mode, dir_mode) == (0o600, 0o700), (oct(file_mode), oct(dir_mode))
    assert json.loads(text)["lease_token"] == "lt_rl_1"
    assert not list(_leases().glob("*")), "a settled rollout's lease was left behind"
    # Never under the tree the agent runs in.
    assert not [p for p in tmp_path.rglob("*")
                if p.is_file() and b"lt_rl_1" in p.read_bytes()]


def test_a_live_holder_keeps_its_lease(tmp_path):
    """Another process on this host that is still running, and a runner in
    this process that is still serving, keep theirs."""
    live = subprocess.Popen(["sleep", "30"])
    try:
        _plant("rl_other_process", pid=live.pid)
        _plant("rl_this_process", pid=os.getpid(), holder="serving")
        _plant("rl_other_host", host="somewhere-else")
        from agent_flywheel import runner as runner_module

        runner_module._LIVE_LEASE_HOLDERS.add("serving")
        try:
            plane = _Plane()
            _serve(tmp_path, plane, n=0)
        finally:
            runner_module._LIVE_LEASE_HOLDERS.discard("serving")
    finally:
        live.kill()
        live.wait()
    assert [c for c in plane.calls if c[0] == "abandon"] == []
    assert len(list(_leases().glob("*.json"))) == 3


def test_an_earlier_process_with_this_pid_is_gone(tmp_path):
    """A restarted container's runner can get the pid its predecessor had."""
    _plant("rl_same_pid", pid=os.getpid(), holder="an-earlier-process")
    plane = _Plane()
    _serve(tmp_path, plane, n=0)
    assert ("abandon", "rl_same_pid", "lt_rl_same_pid", "flywheel_crash") in plane.calls


def test_nothing_is_handed_back_that_is_finished_or_past_its_deadline(tmp_path):
    """Past its deadline nothing can run it, and a result in the outbox IS the
    rollout finishing: the drain delivers it. Either way the file goes."""
    _plant("rl_late", deadline_in=-5)
    _plant("rl_done")
    runner = RolloutRunner(["true"], transport=_Plane(), input_shape="text",
                           artifacts_dir=str(tmp_path))
    rollout = _req(tmp_path, "rl_done")
    spool = runner._spool_path(__import__(
        "agent_flywheel.runner", fromlist=["_attempt_key"])._attempt_key(rollout))
    spool.parent.mkdir(parents=True, exist_ok=True)
    spool.write_text("{}")
    assert runner._hand_back_orphaned_leases() is False
    assert [c for c in runner.transport.calls if c[0] == "abandon"] == []
    assert not list(_leases().glob("*.json"))


def test_an_outage_keeps_the_lease_for_the_next_pass_and_a_refusal_drops_it(tmp_path):
    _plant("rl_outage")
    _plant("rl_gone")
    plane = _Plane(abandon_errors=[
        LeaseLost("HTTP 410: lease lost"),                       # rl_gone
        TransportError("HTTP 503: restarting", status_code=503),  # rl_outage
    ])
    runner = RolloutRunner(["true"], transport=plane, input_shape="text",
                           artifacts_dir=str(tmp_path))
    assert runner._hand_back_orphaned_leases() is True
    assert [p.name for p in _leases().glob("*.json")] == ["rl_outage.json"]
    assert runner._hand_back_orphaned_leases() is False
    assert not list(_leases().glob("*.json"))
    assert [c[1] for c in plane.calls] == ["rl_gone", "rl_outage", "rl_outage"]
