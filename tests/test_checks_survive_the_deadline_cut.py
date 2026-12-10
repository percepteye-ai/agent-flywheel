"""A rollout the SDK cuts off at its deadline reports the checks the agent
recorded up to the cut (``record_check``), and its termination says the SDK
cut it.

A Python entrypoint states its checks on the ``RolloutOutput`` it returns,
and an episode cut at its deadline returns nothing: every check it had
already run was lost with it, and the report carried no termination at all,
so a timed-out episode read as one that stated nothing. These drive the real
runner -- in process, in a child, and as a command -- to a real cut."""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import pytest

import agent_flywheel as fw
from agent_flywheel import ContractViolation, RolloutOutput, RolloutRequest
from agent_flywheel import runner as R
from agent_flywheel.entrypoint import resolve_entrypoint
from agent_flywheel.outcomes import CHECKS_FILENAME

TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)
STANDING = [
    {"id": "db_state", "status": "measured", "value": 0.5, "basis": "env"},
    {"id": "reply_sent", "status": "measured", "value": 1.0},
]


class _NullTransport:
    def claim(self, n): return [], 1000
    def heartbeat(self, r, progress=None): return None
    def report(self, r, o): return {}
    def abandon(self, r, reason, detail=""): return None


@pytest.fixture(autouse=True)
def _child_can_import(monkeypatch):
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH", TESTS_DIR + (os.pathsep + existing if existing else ""))


def _req(tmp_path, rid: str = "rl_cut") -> RolloutRequest:
    return RolloutRequest(
        rollout_id=rid, turn_input="go",
        llm_url=f"https://gw.example.invalid/llm/v1/rollouts/{rid}",
        api_key="perk_x", artifacts_dir=str(tmp_path),
        deadline_ts=time.time() + 60)


def _uncounted(out: RolloutOutput) -> list[dict]:
    return [e for e in out.events if e.get("kind") == "llm_calls_uncounted"]


def _assert_the_cut(out: RolloutOutput, what: str, seconds: int) -> None:
    assert out.exclusion_reason == "deadline_exceeded", out.exclusion_detail
    # No count, and said: never a silent None on the cut either.
    assert out.llm_call_count is None
    (said,) = _uncounted(out)
    assert "no policy call" in said["detail"]
    assert out.checks == STANDING
    assert out.checks_dropped == 0
    assert out.termination == {
        "class": "time_limit",
        "detail": f"the SDK stopped the {what} at its {seconds}s time limit"}
    wire = out.to_wire()
    assert wire["checks"] == STANDING
    assert wire["termination"]["class"] == "time_limit"


def test_an_in_process_entrypoint_cut_at_its_deadline_reports_its_checks(tmp_path):
    """Mutations: skip ``_attach_recorded_checks`` on the in-process exit ->
    checks None, red; skip ``_state_the_cut`` -> termination None, red."""
    sys.path.insert(0, TESTS_DIR)
    try:
        import fixture_agent
        # Hangs past the cut, not for the whole session: an in-process
        # agent's thread outlives the cut, and the interpreter waits for it.
        agent = resolve_entrypoint(fixture_agent.RecordsChecksThenHangs(hang_s=2.5),
                                   input_shape="text")
    finally:
        sys.path.remove(TESTS_DIR)
    out = R.run_rollout_in_process(agent, _req(tmp_path), trajectory_dir=str(tmp_path),
                                   timeout_s=1.0)
    _assert_the_cut(out, "entrypoint", 1)


def test_a_child_cut_at_its_deadline_carries_its_checks_to_the_report(tmp_path):
    """The child's own cut (it writes its result and exits). Mutation: drop
    ``events``/``checks`` from the child's answer path -> red."""
    runner = R.RolloutRunner(
        "fixture_agent:build_records_checks_then_hangs",
        transport=_NullTransport(), input_shape="text",
        artifacts_dir=str(tmp_path), isolation="subprocess", concurrency=1,
        rollout_timeout_s=3.0)
    out = runner.run_one(_req(tmp_path, "rl_child"))
    _assert_the_cut(out, "entrypoint", 3)


def test_a_child_the_parent_kills_still_reports_its_checks(tmp_path, monkeypatch):
    """The parent's kill: the child never answered, so the file is the only
    account left. Mutation: skip the read on the ``timed_out`` branch -> red.
    The parent's clock is shortened; the child's own is not, so it is the
    kill that ends this episode."""
    real = R._run_child_to_result

    def _short(proc, payload, *, timeout_s, grace_s):
        return real(proc, payload, timeout_s=10.0, grace_s=grace_s)

    monkeypatch.setattr(R, "_run_child_to_result", _short)
    runner = R.RolloutRunner(
        "fixture_agent:build_records_checks_then_hangs",
        transport=_NullTransport(), input_shape="text",
        artifacts_dir=str(tmp_path), isolation="subprocess", concurrency=1,
        rollout_timeout_s=60.0)
    out = runner.run_one(_req(tmp_path, "rl_killed"))
    assert "was killed" in (out.exclusion_detail or "")
    assert out.checks == STANDING
    # The child counted no policy call before the kill, and the report says
    # so (``test_policy_call_count_survives_the_kill`` drives one that did).
    # Mutation: skip the statement on the killed child -> no event, red.
    (said,) = _uncounted(out)
    assert ("counted no policy call" in said["detail"]
            and "deadline_exceeded" in said["detail"])
    assert said["counted_through"] == []
    assert out.termination["class"] == "time_limit"
    assert out.termination["detail"].startswith("the SDK stopped the entrypoint")


def _command_agent(tmp_path, body: str) -> list[str]:
    script = tmp_path / "agent.py"
    script.write_text(body)
    return [sys.executable, str(script)]


def test_a_command_cut_at_its_deadline_reports_its_checks_and_what_it_said(tmp_path):
    """A command records through the same call; what it had said of its own
    ending is kept in the cut's detail. Mutation: state the cut before the
    agent's outcome.json is read -> its statement is lost, red."""
    traj = tmp_path / "traj"
    argv = _command_agent(tmp_path, (
        "import json, os, time\n"
        "from agent_flywheel import record_check\n"
        "record_check('db_state', 'measured', value=0.0, basis='env')\n"
        "record_check('reply_sent', 'measured', value=1.0)\n"
        "record_check('db_state', 'measured', value=0.5, basis='env')\n"
        "d = os.environ['PERCEPTEYE_TRAJECTORY_DIR']\n"
        "json.dump({'termination': {'class': 'completed', 'detail': 'replied'}},\n"
        "          open(os.path.join(d, 'outcome.json'), 'w'))\n"
        "time.sleep(60)\n"))
    env = {"PATH": os.environ["PATH"], "PERCEPTEYE_ROLLOUT_ID": "rl_cmd",
           "PERCEPTEYE_TRAJECTORY_DIR": str(traj)}
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    out = R.run_rollout_as_command(argv, _req(tmp_path, "rl_cmd"),
                                   trajectory_dir=str(traj), timeout_s=3.0, env=env)
    assert out.exclusion_reason == "deadline_exceeded"
    assert out.checks == STANDING
    assert out.termination == {
        "class": "time_limit",
        "detail": ("the SDK stopped the command at its 3s time limit; "
                   "the agent reported completed (replied)")}
    # A command's clients run where the SDK patches nothing: its missing
    # count is said, naming the program. Mutation: skip it -> red.
    (said,) = _uncounted(out)
    assert said["unobserved"] == [f"command ({os.path.basename(sys.executable)})"]
    assert "reported no llm_call_count" in said["detail"]


def test_returned_checks_win_and_a_finished_rollout_keeps_its_termination(tmp_path):
    """Recorded checks fill a report that states none; a returned output
    states them whole. A rollout that was not cut keeps what it returned."""
    def agent(_t: str) -> RolloutOutput:
        fw.record_check("recorded", "measured", value=1.0)
        return RolloutOutput(
            final_text="x", checks=[{"id": "returned", "status": "measured", "value": 0.0}],
            termination={"class": "completed", "detail": "done"})

    out = R.run_rollout_in_process(resolve_entrypoint(agent, input_shape="text"),
                                   _req(tmp_path), trajectory_dir=str(tmp_path),
                                   timeout_s=10.0)
    assert [c["id"] for c in out.checks] == ["returned"]
    assert out.termination == {"class": "completed", "detail": "done"}

    def recorded_only(_t: str) -> str:
        fw.record_check("recorded", "measured", value=1.0)
        return "x"

    out = R.run_rollout_in_process(
        resolve_entrypoint(recorded_only, input_shape="text"), _req(tmp_path, "r2"),
        trajectory_dir=str(tmp_path / "t2"), timeout_s=10.0)
    assert out.checks == [{"id": "recorded", "status": "measured", "value": 1.0}]
    assert out.termination is None


def test_an_unreadable_recorded_line_is_counted_never_silent(tmp_path):
    """A line the deadline kill cut short is a check the report cannot
    carry: ``checks_dropped``. Mutation: skip unreadable lines without
    counting -> red."""
    (tmp_path / CHECKS_FILENAME).write_text(
        json.dumps({"id": "a", "status": "measured", "value": 1.0}) + "\n"
        + '{"id": "b", "status": "meas' + "\n"
        + json.dumps({"id": "c", "status": "bogus"}) + "\n")
    out = RolloutOutput(final_text="")
    R._attach_recorded_checks(out, str(tmp_path))
    assert out.checks == [{"id": "a", "status": "measured", "value": 1.0}]
    assert out.checks_dropped == 2


def test_an_answering_child_counts_an_unreadable_line_once(tmp_path):
    """The child read the file when it answered; the parent does not read
    it again. Mutation: read it on the answered path too -> 2, red."""
    runner = R.RolloutRunner(
        "fixture_agent:build_records_only_an_unreadable_check",
        transport=_NullTransport(), input_shape="text",
        artifacts_dir=str(tmp_path), isolation="subprocess", concurrency=1,
        rollout_timeout_s=30.0)
    out = runner.run_one(_req(tmp_path, "rl_answered"))
    assert out.final_text == "ok", out.exclusion_detail
    assert out.checks is None
    assert out.checks_dropped == 1


def test_record_check_is_a_no_op_outside_a_rollout_and_refuses_a_bad_row(tmp_path):
    assert fw.record_check("x", "measured", value=1.0) is False
    # A production turn (``attach().turn()``) captures, but is no rollout:
    # nothing is recorded. Mutation: accept any capture scope -> red.
    from agent_flywheel.outcomes import _RolloutScope

    with _RolloutScope("turn_1", str(tmp_path / "turn"), kind="turn"):
        assert fw.record_check("x", "measured", value=1.0) is False
    assert not (tmp_path / "turn" / CHECKS_FILENAME).exists()

    def agent(_t: str) -> str:
        with pytest.raises(ContractViolation, match="status"):
            fw.record_check("x", "finished")
        return "ok"

    out = R.run_rollout_in_process(resolve_entrypoint(agent, input_shape="text"),
                                   _req(tmp_path), trajectory_dir=str(tmp_path),
                                   timeout_s=10.0)
    assert out.final_text == "ok" and out.checks is None


def test_an_entrypoint_that_raised_says_its_count_is_missing(tmp_path):
    """The agent's own failure is a rollout result, and the count it lacks
    is said like any other. Mutation: leave the raise path unstated -> red."""
    def agent(_t: str) -> str:
        raise RuntimeError("boom")

    out = R.run_rollout_in_process(resolve_entrypoint(agent, input_shape="text"),
                                   _req(tmp_path), trajectory_dir=str(tmp_path),
                                   timeout_s=10.0)
    assert out.exclusion_reason == "entrypoint_error"
    (said,) = _uncounted(out)
    assert "no policy call" in said["detail"]


def test_a_command_that_reports_its_own_count_carries_no_statement(tmp_path):
    argv = _command_agent(tmp_path, "print('done')\n")
    traj = tmp_path / "traj"
    env = {"PATH": os.environ["PATH"], "PERCEPTEYE_TRAJECTORY_DIR": str(traj)}
    out = R.run_rollout_as_command(argv, _req(tmp_path, "rl_cmd_ok"),
                                   trajectory_dir=str(traj), timeout_s=10.0, env=env)
    assert out.final_text == "done"
    assert out.llm_call_count is None
    (said,) = _uncounted(out)
    assert said["unobserved"] == [f"command ({os.path.basename(sys.executable)})"]

    from agent_flywheel.event_stream import CommandOutputProjection

    class _Counts:
        def project(self, stdout: str) -> CommandOutputProjection:
            return CommandOutputProjection(recognized=True, final_text="done",
                                           llm_call_count=2)

    out = R.run_rollout_as_command(argv, _req(tmp_path, "rl_cmd_counted"),
                                   trajectory_dir=str(traj), timeout_s=10.0, env=env,
                                   output_adapter=_Counts())
    assert out.llm_call_count == 2
    assert _uncounted(out) == []
