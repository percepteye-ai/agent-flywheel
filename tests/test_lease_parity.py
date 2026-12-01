"""Both SDKs write a held lease as ONE record, in one place, by one name.

Either SDK hands back what the other left: a Python runner and a Node gateway
serving the same agent on one host share ``$PERCEPTEYE_HOME/leases/<agent>/``,
so a lease one of them wrote and died holding is given back by whichever
starts next. Driven across the process boundary both ways, each writer a
process that has exited by the time the other reads.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

from agent_flywheel.runner import RolloutRunner

from .node_sdk import require_node_sdk, run_node

AGENT = "Agent One/é"


class _Plane:
    agent_id = AGENT

    def __init__(self) -> None:
        self.abandoned: list[tuple[str, str | None, str]] = []

    def claim(self, n):
        return [], 10

    def heartbeat(self, r, *, progress=None):
        return None

    def report(self, r, out):
        return {}

    def abandon(self, r, *, reason, detail=""):
        self.abandoned.append((r.rollout_id, r.lease_token, reason))


def test_node_hands_back_what_a_python_runner_left(tmp_path):
    sdk, node = require_node_sdk()
    home = tmp_path / "home"
    writer = textwrap.dedent(f"""
        import time
        from agent_flywheel import RolloutRequest
        from agent_flywheel.runner import RolloutRunner

        class Plane:
            agent_id = {AGENT!r}

        runner = RolloutRunner(["true"], transport=Plane(), input_shape="text",
                               artifacts_dir={str(tmp_path / "artifacts")!r})
        runner._hold_lease(RolloutRequest(
            rollout_id="rl_py", turn_input="t", llm_url="", api_key="",
            artifacts_dir="", deadline_ts=time.time() + 120,
            lease_token="lt_from_python"))
        print(runner._held_leases[next(iter(runner._held_leases))])
    """)
    written = subprocess.run(
        [sys.executable, "-c", writer], capture_output=True, text=True, check=True,
        env={**os.environ, "PERCEPTEYE_HOME": str(home)},
    ).stdout.strip()

    script = (
        "import { createLeaseJournal, leaseDir, leaseFileName } from './src/leases.js';\n"
        "import { join } from 'node:path';\n"
        f"const env = {{ PERCEPTEYE_HOME: {json.dumps(str(home))} }};\n"
        f"const dir = leaseDir({json.dumps(AGENT)}, env);\n"
        "const journal = createLeaseJournal({ dir });\n"
        "const abandoned = [];\n"
        "await journal.handBack(async (r, { reason }) => {\n"
        "  abandoned.push([r.rolloutId, r.leaseToken, reason]);\n"
        "});\n"
        "console.log(JSON.stringify({\n"
        "  path: join(dir, leaseFileName('rl_py', 'lt_from_python')), abandoned,\n"
        "}));\n"
    )
    answer = json.loads(run_node(sdk, node, script))
    assert answer["path"] == written, "the two SDKs name the lease differently"
    assert answer["abandoned"] == [["rl_py", "lt_from_python", "flywheel_crash"]]


def test_python_hands_back_what_a_node_gateway_left(tmp_path, monkeypatch):
    sdk, node = require_node_sdk()
    home = tmp_path / "home"
    script = (
        "import { createLeaseJournal, leaseDir } from './src/leases.js';\n"
        f"const env = {{ PERCEPTEYE_HOME: {json.dumps(str(home))} }};\n"
        f"const journal = createLeaseJournal({{ dir: leaseDir({json.dumps(AGENT)}, env) }});\n"
        "journal.hold({ rolloutId: 'rl_node', leaseToken: 'lt_from_node',\n"
        "  deadlineTs: Date.now() / 1000 + 120 });\n"
    )
    run_node(sdk, node, script)

    monkeypatch.setenv("PERCEPTEYE_HOME", str(home))
    plane = _Plane()
    runner = RolloutRunner(["true"], transport=plane, input_shape="text",
                           artifacts_dir=str(tmp_path / "artifacts"))
    assert runner._hand_back_orphaned_leases() is False
    assert plane.abandoned == [("rl_node", "lt_from_node", "flywheel_crash")]
    assert not list(runner._lease_root().glob("*.json"))
