"""A child that never answers still reports the policy calls it counted.

The child counts its policy calls (``policy_calls``) in its own memory, so a
child the parent killed at its deadline, or one that crashed, took its count
with it: the rollout went out with no ``llm_call_count`` and the control
plane held it out of training as ``llm_calls_unobserved``, however many of
its calls the gateway had served. The child now writes the running count to
``policy_calls.json`` in its trajectory directory as each call lands, and the
parent reports what it finds there. These drive the real child and the real
kill against a real local gateway.
"""
from __future__ import annotations

import http.server
import json
import os
import pathlib
import threading
import time

import pytest

from agent_flywheel import RolloutOutput, RolloutRequest
from agent_flywheel import runner as R
from agent_flywheel.policy_calls import (
    COUNT_FILENAME,
    count_policy_calls,
    is_count_file,
    read_persisted_count,
)

TESTS_DIR = str(pathlib.Path(__file__).resolve().parent)


class _NullTransport:
    def claim(self, n): return [], 1000
    def heartbeat(self, r, progress=None): return None
    def report(self, r, o): return {}
    def abandon(self, r, reason, detail=""): return None


class _Gateway(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(500 if "/fail/" in self.path else 200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *a: object) -> None:
        pass


@pytest.fixture()
def gateway():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(autouse=True)
def _child_can_import(monkeypatch):
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH", TESTS_DIR + (os.pathsep + existing if existing else ""))


def _uncounted(out: RolloutOutput) -> list[dict]:
    return [e for e in out.events if e.get("kind") == "llm_calls_uncounted"]


def _run_child(spec: str, gateway: str, tmp_path, monkeypatch, *,
               parent_kills: bool, rid: str) -> RolloutOutput:
    if parent_kills:
        # The parent's clock is shortened; the child's own is not, so it is
        # the parent's kill that ends the episode.
        real = R._run_child_to_result

        def _short(proc, payload, *, timeout_s, grace_s):
            return real(proc, payload, timeout_s=6.0, grace_s=grace_s)

        monkeypatch.setattr(R, "_run_child_to_result", _short)
    runner = R.RolloutRunner(
        spec, transport=_NullTransport(), input_shape="text",
        artifacts_dir=str(tmp_path), isolation="subprocess", concurrency=1,
        rollout_timeout_s=60.0)
    req = RolloutRequest(
        rollout_id=rid, turn_input="go",
        llm_url=f"{gateway}/llm/v1/rollouts/{rid}", api_key="perk_x",
        artifacts_dir=str(tmp_path), deadline_ts=time.time() + 120)
    return runner.run_one(req)


def test_a_child_the_parent_kills_reports_the_calls_it_had_counted(
        gateway, tmp_path, monkeypatch):
    """Mutation: drop the read of ``policy_calls.json`` on the unanswered
    exit -> no count and an event, red. Mutation: count a refused call ->
    3, red."""
    out = _run_child("fixture_agent:build_calls_the_policy_then_hangs",
                     gateway, tmp_path, monkeypatch, parent_kills=True,
                     rid="rl_killed_count")
    assert "was killed" in (out.exclusion_detail or ""), out.exclusion_detail
    assert out.llm_call_count == 2
    assert _uncounted(out) == []
    assert out.to_wire()["llm_call_count"] == 2


def test_a_child_that_crashes_reports_the_calls_it_had_counted(
        gateway, tmp_path, monkeypatch):
    out = _run_child("fixture_agent:build_calls_the_policy_then_crashes",
                     gateway, tmp_path, monkeypatch, parent_kills=False,
                     rid="rl_crashed_count")
    assert out.exclusion_reason == "flywheel_crash", out.exclusion_detail
    assert out.llm_call_count == 2
    assert _uncounted(out) == []


def test_a_killed_child_that_counted_nothing_still_says_so(
        gateway, tmp_path, monkeypatch):
    """Only where nothing was ever written: the event, never a silent None.
    The fixture agent records checks and hangs without a policy call."""
    out = _run_child("fixture_agent:build_records_checks_then_hangs",
                     gateway, tmp_path, monkeypatch, parent_kills=True,
                     rid="rl_killed_nothing")
    assert out.llm_call_count is None
    (said,) = _uncounted(out)
    assert "counted no policy call" in said["detail"]
    assert "deadline_exceeded" in said["detail"]


def test_the_count_is_written_as_each_answered_call_lands(gateway, tmp_path):
    """The file holds the running count, replaced whole, never a refused
    call, and nothing is written for a rollout that counted nothing.
    Mutation: skip ``_persist`` -> no file, red."""
    import httpx

    llm = f"{gateway}/llm/v1/rollouts/rl_live"
    with count_policy_calls(llm, persist_to=str(tmp_path)) as calls:
        assert read_persisted_count(tmp_path) is None
        httpx.post(f"{llm}/chat/completions", json={})
        assert read_persisted_count(tmp_path) == 1
        httpx.post(f"{llm}/fail/chat/completions", json={})
        assert read_persisted_count(tmp_path) == 1
        httpx.post(f"{llm}/chat/completions", json={})
        assert read_persisted_count(tmp_path) == 2
        assert calls.value == 2
    assert json.loads((tmp_path / COUNT_FILENAME).read_text()) == {"llm_call_count": 2}
    assert [p.name for p in tmp_path.iterdir()] == [COUNT_FILENAME]


@pytest.mark.parametrize("text", [
    "", "{", "[2]", '{"llm_call_count": "2"}', '{"llm_call_count": true}',
    '{"llm_call_count": 0}', '{"llm_call_count": -1}', '{"llm_call_count": 1.5}',
])
def test_a_count_file_that_does_not_hold_a_positive_integer_is_no_count(
        tmp_path, text):
    (tmp_path / COUNT_FILENAME).write_text(text)
    assert read_persisted_count(tmp_path) is None


def test_the_count_file_is_never_collected_as_the_agents_work(tmp_path):
    """The SDK's bookkeeping, and a replacement a kill left half-written,
    are not the agent's artifacts; the agent's own file still is. Mutation:
    drop the ``is_count_file`` exclusion -> collected, red."""
    class _T:
        agent_id = "a"
    runner = R.RolloutRunner("fixture_agent:build_records_checks_then_hangs",
                             transport=_T(), input_shape="text",
                             artifacts_dir=str(tmp_path),
                             isolation="subprocess")
    req = RolloutRequest(rollout_id="rl_art", turn_input="t", llm_url="u",
                         api_key="k", artifacts_dir=str(tmp_path),
                         deadline_ts=time.time() + 60)
    root = tmp_path / "_percepteye" / R._attempt_key(req)
    root.mkdir(parents=True)
    (root / COUNT_FILENAME).write_text('{"llm_call_count": 2}')
    (root / f"{COUNT_FILENAME}.123.456.tmp").write_text('{"llm_c')
    (root / "answer.txt").write_text("42")
    (root / "sub").mkdir()
    (root / "sub" / COUNT_FILENAME).write_text("the agent's own")
    out = RolloutOutput(final_text="")
    runner._collect_artifacts(req, out)
    assert sorted(out.artifacts) == ["answer.txt", f"sub/{COUNT_FILENAME}"]
    assert is_count_file(COUNT_FILENAME) and not is_count_file("answer.txt")


def test_a_commands_own_count_named_file_is_its_work(tmp_path):
    """A command runs IN the trajectory directory and the SDK writes no
    count for it, so a file of that name there is the command's artifact,
    never silently dropped. Mutation: exclude it on the command path too ->
    not collected, red."""
    class _T:
        agent_id = "a"
    runner = R.RolloutRunner(["true"], transport=_T(), input_shape="text",
                             artifacts_dir=str(tmp_path))
    req = RolloutRequest(rollout_id="rl_cmd_art", turn_input="t", llm_url="u",
                         api_key="k", artifacts_dir=str(tmp_path),
                         deadline_ts=time.time() + 60)
    root = tmp_path / "_percepteye" / R._attempt_key(req)
    root.mkdir(parents=True)
    (root / COUNT_FILENAME).write_text('{"calls": "mine"}')
    out = RolloutOutput(final_text="")
    runner._collect_artifacts(req, out)
    assert sorted(out.artifacts) == [COUNT_FILENAME]
