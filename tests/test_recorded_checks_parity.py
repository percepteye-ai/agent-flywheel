"""ONE reading of the checks an agent recorded as they landed, in two
languages.

``checks.jsonl`` is written by ``record_check`` here and by ``recordCheck``
in the Node SDK -- or by a command agent in any language -- and read when the
rollout is reported, including when the SDK cut it off at its deadline. Each
file in ``FILES`` is read by ``outcomes.read_recorded_checks`` and by Node's
``readRecordedChecks``, and the two answers compared: which rows stand, in
what order, and how many lines could not be read (``checks_dropped``).

The skip rule is ``tests/node_sdk.py``'s.
"""
from __future__ import annotations

import json

import pytest

from agent_flywheel.outcomes import CHECKS_FILENAME, read_recorded_checks

from .node_sdk import require_node_sdk, run_node


def _rows(*rows: object) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


_A = {"id": "a", "status": "measured", "value": 1.0, "basis": "env"}
_B = {"id": "b", "status": "abstained"}

#: name -> the file's text, exactly as an agent might leave it.
FILES: dict[str, str] = {
    "two rows": _rows(_A, _B),
    "an id recorded again: the later row stands, in first-landed order": _rows(
        _A, _B, {"id": "a", "status": "measured", "value": 0.0}),
    "a line the deadline kill cut short": _rows(_A) + '{"id": "b", "stat',
    "a status outside the vocabulary": _rows(_A, {"id": "c", "status": "done"}),
    "a value on a check that was not measured": _rows(
        {"id": "c", "status": "error", "value": 1.0}),
    "a key the contract does not declare": _rows({**_B, "score": 1}),
    "NaN as a value": '{"id": "c", "status": "measured", "value": NaN}\n',
    "a line that is not an object": "[1, 2]\n" + _rows(_B),
    "blank lines and CRLF": "\n" + _rows(_A).replace("\n", "\r\n") + "\n\n",
    "a separator character inside a string": _rows(
        {"id": "x\u2028y", "status": "measured", "value": 1.0}),
    "every line unreadable": "not json\n{\n",
    "empty": "",
}

_NODE = r"""
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { CHECKS_FILENAME, readRecordedChecks } from "./src/trajectory.js";
let raw = "";
for await (const chunk of process.stdin) raw += chunk;
const out = {};
for (const [name, text] of Object.entries(JSON.parse(raw))) {
  const dir = mkdtempSync(join(tmpdir(), "checks-parity-"));
  writeFileSync(join(dir, CHECKS_FILENAME), text, "utf8");
  out[name] = readRecordedChecks(dir);
}
process.stdout.write(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def node() -> dict[str, dict]:
    sdk, binary = require_node_sdk()
    return json.loads(run_node(sdk, binary, _NODE, stdin=json.dumps(FILES)))


@pytest.mark.parametrize("name", sorted(FILES))
def test_both_sdks_read_the_same_recorded_checks(node, name, tmp_path):
    (tmp_path / CHECKS_FILENAME).write_text(FILES[name], encoding="utf-8")
    checks, unreadable = read_recorded_checks(tmp_path)
    assert node[name] == {"checks": checks, "unreadable": unreadable}, name


def test_the_table_is_not_agreement_on_nothing(node):
    """Both readers answering nothing to everything would pass the table."""
    assert node["an id recorded again: the later row stands, in first-landed order"] == {
        "checks": [{"id": "a", "status": "measured", "value": 0}, _B],
        "unreadable": 0}
    assert node["a line the deadline kill cut short"] == {"checks": [_A], "unreadable": 1}
    assert node["every line unreadable"] == {"checks": None, "unreadable": 2}
    assert node["empty"] == {"checks": None, "unreadable": 0}
