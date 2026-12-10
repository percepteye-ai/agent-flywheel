"""The agent's own code digest (``agent_code``): its entrypoint module tree,
never the SDK release, the serving width, installed code or its outputs.
tau3 de45f949 (2026-12-04): a bug-fix SDK upgrade made the same agent
another measurement; a code change with the same prompt and tools must
still be one."""
from __future__ import annotations

import sys
from pathlib import Path

from agent_flywheel import agent_code as AC

#: The cross-SDK golden: the Node SDK's test computes this same value for the
#: same tree (tests/agent-code.test.js).
GOLDEN_TREE = {
    "pyproject.toml": "[project]\nname='a'\ndependencies=['agent-flywheel==0.6.4']\n",
    "agent/__init__.py": "",
    "agent/serve.py": "def build():\n    return 1\n",
    "agent/prompts/system.j2": "You are {{ role }}.\n",
    "agent/data.json": "{\"x\": 1}\n",
    "README.md": "# a\n",
}
GOLDEN = "bb66d4c5aa0eb69e483d68d27ba69af3157322aab08543badef2e2f3eb7eb488"


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


def _digest(root: Path, **kw) -> str | None:
    return AC.digest_tree(AC.project_root(root / "agent" / "serve.py"), **kw)


def test_the_golden_tree_digests_to_the_value_both_sdks_share(tmp_path):
    assert _digest(_tree(tmp_path, GOLDEN_TREE)) == GOLDEN


def test_the_same_code_is_the_same_digest_whatever_serves_it(tmp_path):
    """Mutations: hash a dependency manifest (it pins the SDK release), or
    walk installed code / environments / outputs -> red."""
    root = _tree(tmp_path, GOLDEN_TREE)
    before = _digest(root)
    (root / "pyproject.toml").write_text(
        "[project]\nname='a'\ndependencies=['agent-flywheel==0.6.5']\n")
    (root / "uv.lock").write_text("agent-flywheel 0.6.5\n")
    _tree(root, {".venv/lib/python3.12/site-packages/agent_flywheel/x.py": "v=2\n",
                 "node_modules/@percepteye/agent-flywheel/index.js": "x\n",
                 "agent/__pycache__/serve.cpython-312.pyc": "x",
                 "agent/notes.md": "changed\n", "agent/data.json": "{\"x\": 2}\n",
                 "out/episode.py": "written by a run\n"})
    assert _digest(root, exclude=[root / "out"]) == before


def test_a_change_to_the_agents_own_code_is_another_digest(tmp_path):
    """Mutation: hash only the entrypoint file, or skip templates -> red."""
    root = _tree(tmp_path, GOLDEN_TREE)
    before = _digest(root)
    for rel, text in (("agent/serve.py", "def build():\n    return 2\n"),
                      ("agent/tools/lookup.py", "def lookup(): ...\n"),
                      ("agent/prompts/system.j2", "You are {{ role }}!\n")):
        _tree(root, {rel: text})
        after = _digest(root)
        assert after and after != before, rel
        before = after


def test_the_entrypoint_is_found_from_spec_command_and_object(tmp_path, monkeypatch):
    root = _tree(tmp_path, GOLDEN_TREE)
    monkeypatch.syspath_prepend(str(root))
    for m in [m for m in sys.modules if m == "agent" or m.startswith("agent.")]:
        monkeypatch.delitem(sys.modules, m)
    serve = (root / "agent" / "serve.py").resolve()
    assert AC.entrypoint_file(spec="agent.serve:build").resolve() == serve
    assert AC.entrypoint_file(command=["python", "-m", "agent.serve"]).resolve() == serve
    assert AC.entrypoint_file(command=["python", str(serve)]).resolve() == serve
    import agent.serve as mod

    assert AC.entrypoint_file(obj=mod.build).resolve() == serve
    assert AC.entrypoint_file(command=["/bin/agent-binary"]) is None


def test_registration_sends_it_and_never_the_sdk_release(tmp_path):
    """The producer: registration's payload carries ``agent_code_sha256``,
    computed from the runner and the artifacts dir only. Mutation: drop it
    from the payload -> red."""
    import inspect

    import agent_flywheel as AF

    src = inspect.getsource(AF)
    assert 'payload["agent_code_sha256"] = code_sha' in src
    assert "sdk" not in inspect.signature(AC.agent_code_sha256).parameters


def test_a_link_is_never_read_as_code(tmp_path):
    """One value for one tree in both SDKs: the Node walk skips a symlink,
    so this one does. Mutation: follow links -> red."""
    root = _tree(tmp_path / "p", GOLDEN_TREE)
    outside = _tree(tmp_path / "o", {"x.py": "print('outside')\n"})
    (root / "agent" / "linked.py").symlink_to(outside / "x.py")
    assert _digest(root) == GOLDEN


def test_the_sdks_own_package_is_never_the_agents_code(tmp_path):
    """A vendored SDK beside the agent is not the agent. Mutation: drop
    ``agent_flywheel`` from PRUNED_DIRS -> red."""
    root = _tree(tmp_path, {**GOLDEN_TREE,
                            "agent_flywheel/__init__.py": "VERSION='0.6.5'\n"})
    assert _digest(root) == GOLDEN


#: The PINNED golden: the agent's own directory of the golden tree, which the
#: Node SDK's test pins to the same value (tests/agent-code.test.js).
PINNED_GOLDEN = "6df5d7f1f8b0c09e2408adbe32aa8f7b69b3a7654c1a552769364583e38a2059"


def test_a_pinned_root_digests_to_the_value_both_sdks_share(tmp_path):
    root = _tree(tmp_path, GOLDEN_TREE)
    code = AC.agent_code(None, pinned=AC.pinned_code_root(root / "agent"))
    assert (code.sha256, code.files, code.decided_by) == (
        PINNED_GOLDEN, 3, "agent_code_root=")
