"""A run cancelled under the flywheel must not stop it claiming the next run.

Cancelling a run abandons its open rollouts; every result the agent then
delivers for them is answered ``409 {"error": "late_report", "recorded":
true}`` -- KEPT on the row, not counted. 0.6.0 counted each as a permanent
refusal, so three in a row tripped the brake and the flywheel "stopped
claiming": cancelling τ³ run 2b732c55 (2026-12-02) stopped both agent
processes, and the next run's baseline sat unclaimed.

A recorded late report is a DELIVERED outcome (settled like a delivery, the
brake starting over), and no 409 -- a dropped late report, a
``result_conflict`` -- counts toward the brake: each is about one rollout's
state, never the flywheel's configuration."""
from __future__ import annotations

import warnings

from agent_flywheel.errors import TransportError
from tests.test_an_outcome_is_never_silently_dropped import (
    ScriptedTransport,
    _outbox,
    _req,
    _runner,
    _script,
    _spooled,
)


def _late(rid: str, *, recorded: bool = True) -> TransportError:
    detail = ("rollout was abandoned (cancelled); kept as a late report and "
              "not counted")
    return TransportError(
        f"POST /rollouts/{rid}/result -> HTTP 409: {detail}", status_code=409,
        body={"detail": {"error": "late_report", "recorded": recorded,
                         "detail": detail}},
    )


def _serve(tmp_path, verdicts, n=6):
    batches = [[_req(tmp_path, f"rl_{i}")] for i in range(1, n + 1)]
    tr = ScriptedTransport(batches, verdicts=verdicts)
    runner = _runner(tmp_path, tr, ["sh", _script(tmp_path, 'echo "hi"\n')])
    events: list = []
    runner._emit = lambda kind, payload: events.append((kind, payload))  # type: ignore[method-assign]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runner.serve_forever(max_rollouts=n)
    return tr, [str(w.message) for w in caught], events


def test_a_cancelled_runs_late_reports_never_stop_claiming(tmp_path):
    """Five recorded late reports in a row, then live work: every rollout is
    still claimed, nothing brakes, and nothing waits to be resent. Mutation:
    count a recorded late report as a permanent refusal (braked after three,
    red)."""
    tr, messages, events = _serve(
        tmp_path, [_late(f"rl_{i}") for i in range(1, 6)])
    assert not [m for m in messages if "stopped claiming" in m], messages
    assert len(tr.handed_out) == 6
    assert tr.reported == ["rl_6"]
    # Delivered: out of the retry set and not retired as refused.
    assert _spooled(tmp_path) == []
    assert not list(_outbox(tmp_path).glob("*.refused-*"))
    late = [p for kind, p in events if kind == "rollout_reported" and p.get("late_report")]
    assert [p["rollout_id"] for p in late] == [f"rl_{i}" for i in range(1, 6)]


def test_a_dropped_late_report_or_a_conflict_never_brakes_either(tmp_path):
    """A late report the row could not keep (past its cap) and a
    ``result_conflict`` are still one rollout's state: retired (never
    resent), kept on disk, and never counted. Mutation: count every
    permanent 409 toward the brake (red)."""
    conflict = TransportError(
        "POST /rollouts/rl_x/result -> HTTP 409: result_conflict", status_code=409,
        body={"detail": {"error": "result_conflict", "detail": "different result"}})
    verdicts = [_late("rl_1", recorded=False), conflict, _late("rl_3", recorded=False),
                conflict, _late("rl_5", recorded=False)]
    tr, messages, _events = _serve(tmp_path, verdicts)
    assert not [m for m in messages if "stopped claiming" in m], messages
    assert len(tr.handed_out) == 6
    assert len(list(_outbox(tmp_path).glob("*.refused-409"))) == 5


def test_a_configuration_refusal_still_brakes_after_late_reports(tmp_path):
    """The brake still does its job: a key that cannot report is a fault on
    every delivery. A recorded late report in between starts the count over,
    as a delivery does. Mutation: never brake (red)."""
    forbidden = TransportError(
        "POST /rollouts/rl/result -> HTTP 403: missing scope rollout.report",
        status_code=403)
    tr, messages, _events = _serve(
        tmp_path, [_late("rl_1"), forbidden, forbidden, forbidden] + [forbidden] * 8)
    assert [m for m in messages if "stopped claiming" in m], messages
    assert len(tr.handed_out) < 6


def test_a_recorded_late_report_starts_the_count_over_as_a_delivery_does(tmp_path):
    """Two refusals, a recorded late report, two more refusals: never three in
    a row, so no brake -- the late report proved the key delivers. Mutation:
    leave the count where it was (the fourth refusal brakes, red)."""
    forbidden = TransportError(
        "POST /rollouts/rl/result -> HTTP 403: missing scope rollout.report",
        status_code=403)
    tr, messages, _events = _serve(
        tmp_path, [forbidden, forbidden, _late("rl_3"), forbidden, forbidden])
    assert not [m for m in messages if "stopped claiming" in m], messages
    assert len(tr.handed_out) == 6


def test_the_http_client_carries_the_refusals_body():
    """The runner reads ``recorded`` off ``TransportError.body``: the client
    must carry the answer's JSON object on the terminal 4xx (the Node SDK's
    ``body`` too). Mutation: drop ``body=`` from the raise (None, red)."""
    import httpx
    import pytest

    from agent_flywheel._http import ControlPlaneClient

    answer = {"detail": {"error": "late_report", "recorded": True, "detail": "kept"}}
    client = ControlPlaneClient(
        "http://cp.invalid", "pfk_test", max_attempts=1,
        client=httpx.Client(transport=httpx.MockTransport(
            lambda request: httpx.Response(409, json=answer))))
    with pytest.raises(TransportError) as caught:
        client.request("POST", "/rollouts/rl_1/result", json_body={})
    assert caught.value.status_code == 409
    assert caught.value.body == answer
