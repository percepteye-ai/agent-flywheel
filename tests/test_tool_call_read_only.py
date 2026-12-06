"""A call's own effect: ``read_only`` on the tool call the agent executed.

The control plane credits a successful READ and withholds credit from a write
it has no reference for, so it must tell them apart. A tool-level declaration
does that for a tool with one effect; a generic dispatcher
(``call_tool(name=..., args=...)``) reads on one call and writes on the next,
and only the agent that ran the call knows which. Unstated, the call is
classified from its name, and one that cannot be proven a read is a write.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_flywheel.contract import ToolCallOutcome
from agent_flywheel.errors import ContractViolation
from agent_flywheel.export import _tool_call as export_tool_call
from agent_flywheel.outcomes import Trajectory, record_tool_call
from agent_flywheel.runner import _output_from_wire


def _call(**kw):
    return ToolCallOutcome(name="call_tool", arguments={}, outcome="ok",
                           status_code=None, **kw)


@pytest.mark.parametrize("value", [True, False])
def test_a_stated_effect_rides_the_wire(value):
    assert _call(read_only=value).to_wire()["read_only"] is value


def test_an_unstated_effect_is_absent_from_the_wire():
    """Absent means unstated, never a claim either way."""
    assert "read_only" not in _call().to_wire()


@pytest.mark.parametrize("value", ["yes", 1, 0, "true"])
def test_an_effect_that_is_not_a_bool_is_refused(value):
    with pytest.raises(ContractViolation):
        _call(read_only=value)


def test_the_effect_round_trips_through_the_file(monkeypatch, tmp_path):
    """Mutation: drop ``read_only`` from ``Trajectory.read`` -- the call
    reads back unstated."""
    monkeypatch.setenv("PERCEPTEYE_ROLLOUT_ID", "rl_x")
    monkeypatch.setenv("PERCEPTEYE_TRAJECTORY_DIR", str(tmp_path))
    record_tool_call("call_tool", {"name": "get_balance"}, outcome="ok",
                     status_code=None, read_only=True)
    record_tool_call("call_tool", {"name": "transfer"}, outcome="ok",
                     status_code=None, read_only=False)
    record_tool_call("search", {}, outcome="ok", status_code=None)
    raw = [json.loads(line) for line in
           (tmp_path / "tool_calls.jsonl").read_text().splitlines()]
    assert [r.get("read_only") for r in raw] == [True, False, None]
    assert [c.read_only for c in Trajectory(tmp_path).read()] == [
        True, False, None]


def test_the_effect_crosses_the_process_boundary():
    """A command agent's child reports its calls on the wire; the parent must
    not be where the effect is lost.
    Mutation: drop ``read_only`` from ``_output_from_wire``."""
    out = _output_from_wire({"final_text": "", "tool_calls": [
        _call(read_only=True).to_wire(), _call().to_wire()]})
    assert [c.read_only for c in out.tool_calls] == [True, None]


def test_the_export_carries_the_effect():
    assert export_tool_call(_call(read_only=False))["read_only"] is False
    assert "read_only" not in export_tool_call(_call())


def test_the_published_schema_declares_it():
    schema = json.loads((Path(__file__).resolve().parents[1] / "schema"
                         / "flywheel-1.json").read_text(encoding="utf-8"))
    record = schema["$defs"]["ToolCallRecord"]
    assert record["additionalProperties"] is False
    assert record["properties"]["read_only"]["type"] == ["boolean", "null"]
