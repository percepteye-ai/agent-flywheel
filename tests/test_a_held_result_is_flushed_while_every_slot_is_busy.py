"""A result the control plane could not take is resent within seconds, even
while every slot is busy.

A held result used to be retried only by the drain in front of a claim, which
runs when a slot frees, with a backoff starting at 10s and growing to ten
minutes. On a worker whose slots were all running long rollouts, a result that
failed to send because the control plane was restarting for a few seconds
waited for one of those rollouts to finish. Whoever was waiting for that
result stopped at the rollout's deadline and recorded the episode as lost,
and the result that landed afterwards was never read.

Mutation: drop the background flush (or restore the 10s/600s backoff) -- red.
"""
from __future__ import annotations

import threading
import time
import warnings

from agent_flywheel import TASK, RolloutRequest
from agent_flywheel.errors import TransportError
from agent_flywheel.runner import RolloutRunner

#: How long the second rollout holds the only slot.
SLOW_S = 6.0


def _req(tmp_path, rid: str, task: str) -> RolloutRequest:
    return RolloutRequest(
        rollout_id=rid, turn_input=task, llm_url="https://gw.invalid/v1",
        api_key="k", artifacts_dir=str(tmp_path),
        deadline_ts=time.time() + 120, lease_token=f"lt_{rid}",
    )


class _RestartingControlPlane:
    """Refuses the first report with a 503, as a control plane that is
    restarting does, and takes everything after it."""

    agent_id = "a"

    def __init__(self, tmp_path) -> None:
        self.queue = [_req(tmp_path, "rl_fast", "fast"),
                      _req(tmp_path, "rl_slow", "slow")]
        self.lock = threading.Lock()
        self.reports: list[tuple[str, float, bool]] = []

    def claim(self, n):
        with self.lock:
            return ([self.queue.pop(0)] if self.queue else []), 10

    def heartbeat(self, r, *, progress=None):
        return None

    def report(self, r, out):
        with self.lock:
            first = not self.reports
            self.reports.append((r.rollout_id, time.monotonic(), not first))
        if first:
            raise TransportError("HTTP 503: restarting", status_code=503)
        return {}

    def abandon(self, r, *, reason, detail=""):
        return None


def test_a_held_result_lands_while_the_only_slot_runs_a_long_rollout(tmp_path):
    tr = _RestartingControlPlane(tmp_path)
    script = f'if [ "$1" = slow ]; then sleep {SLOW_S}; fi; echo done'
    runner = RolloutRunner(["sh", "-c", script, "sh", TASK], transport=tr,
                           input_shape="text", artifacts_dir=str(tmp_path),
                           concurrency=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        delivered = runner.serve_forever(max_rollouts=2)

    fast = [(t, landed) for rid, t, landed in tr.reports if rid == "rl_fast"]
    slow = [t for rid, t, _ in tr.reports if rid == "rl_slow"]
    assert len(fast) == 2 and fast[1][1], f"the held result never landed: {tr.reports}"
    assert slow, f"the long rollout never reported: {tr.reports}"
    waited = fast[1][0] - fast[0][0]
    assert waited < 4.5, (
        f"the held result waited {waited:.1f}s to be resent; a control plane "
        f"back after a few seconds should have it within a few seconds"
    )
    assert fast[1][0] < slow[0], (
        "the held result was resent only after the long rollout freed the "
        "slot: nothing sends a held result while every slot is busy"
    )
    # Both results landed, and the one the background flush delivered counts.
    assert delivered == 2, delivered


def test_only_a_result_the_control_plane_could_not_take_is_retried_quickly(tmp_path):
    """Short backoff is for an outage; a refusal only a person can fix (401,
    403: a reissued key) keeps the long one, or every held result would be
    resent twice a minute for the week it is kept."""
    runner = RolloutRunner(["true"], transport=_RestartingControlPlane(tmp_path),
                           input_shape="text", artifacts_dir=str(tmp_path))
    path = tmp_path / "held.json"

    def delay(attempts: int, *, refused: bool) -> float:
        before = time.time()
        runner._schedule_retry(path, {"attempts": attempts}, refused=refused)
        return runner._retry_due[path.name] - before

    assert delay(1, refused=False) <= 2.5
    assert delay(30, refused=False) <= 36.0
    assert delay(1, refused=True) >= 8.0
    assert delay(30, refused=True) >= 480.0
