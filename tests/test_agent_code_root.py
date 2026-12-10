"""The root ``agent_code_sha256`` digests is SAID at registration and can be
PINNED (``serve(agent_code_root=)`` / ``PERCEPTEYE_AGENT_CODE_ROOT``).

An agent in a subdirectory of a repository with no marker of its own was
digested from the repository's ``.git``: editing a test or a data script
beside it voided every measurement of the agent, and nothing told the
customer which tree "the agent's code" was."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

import agent_flywheel as fw
from agent_flywheel import CONTRACT_VERSION, ConfigurationError
from agent_flywheel import agent_code as AC


class _FakeTransport:
    built = 0

    def __init__(self, client, agent_id):
        type(self).built += 1
        self.agent_id = agent_id
        self.registered: dict | None = None

    def health(self):
        return {"contract_versions_supported": [CONTRACT_VERSION]}

    def register(self, spec):
        self.registered = spec
        return {"agent_id": self.agent_id, "grade": "advisory", "grade_reasons": []}

    def claim(self, max_rollouts):
        return [], 0


@pytest.fixture
def repo(tmp_path):
    """A repository whose agent has no marker of its own: the nearest
    marker above the entrypoint is the repository's ``.git``."""
    root = tmp_path / "repo"
    for rel, text in {
        ".git/HEAD": "ref: refs/heads/main\n",
        "agent/serve.py": "print('serving')\n",
        "agent/tools.py": "def t():\n    return 1\n",
        "tests/test_agent.py": "def test_x():\n    assert True\n",
        "scripts/load_data.py": "rows = 1\n",
    }.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return root


@pytest.fixture
def serve(monkeypatch, tmp_path):
    box: dict = {}

    def _factory(client, agent_id):
        box["tr"] = _FakeTransport(client, agent_id)
        return box["tr"]

    monkeypatch.setattr(fw, "AttachTransport", _factory)
    monkeypatch.setenv("PERCEPTEYE_CONTROL_PLANE_URL", "https://cp.invalid/v1")
    monkeypatch.setenv("PERCEPTEYE_API_KEY", "perk_test")
    monkeypatch.delenv(AC.ROOT_ENV, raising=False)
    out = tmp_path / "out"

    def _run(repo: Path, **kw) -> dict | None:
        box.pop("tr", None)
        fw.serve([sys.executable, str(repo / "agent" / "serve.py")],
                 agent_id="a1", input_shape="text", artifacts_dir=str(out),
                 max_rollouts=0, **kw)
        return box["tr"].registered

    return _run


def _code_line(text: str) -> str:
    lines = [ln for ln in text.splitlines() if "agent code:" in ln]
    assert len(lines) == 1, text
    return lines[0]


def test_registration_says_the_root_it_digested_how_and_how_many_files(
    serve, repo, capsys,
):
    """Mutation: drop the printed line from serve() -> red."""
    spec = serve(repo)
    line = _code_line(capsys.readouterr().out)
    assert str(repo.resolve()) in line
    assert "holding .git" in line
    assert "4 file(s)" in line            # agent x2, tests, scripts
    assert spec["agent_code_sha256"][:12] in line
    assert AC.ROOT_ENV in line and "agent_code_root=" in line


def test_a_pinned_root_digests_only_the_agent(serve, repo, capsys):
    """Unpinned, a test beside the agent is the agent's code; pinned to the
    agent's directory, editing it leaves the digest alone. Mutation: ignore
    the argument -> the digest moves with the test file, red."""
    agent_dir = repo / "agent"
    pinned = serve(repo, agent_code_root=str(agent_dir))
    line = _code_line(capsys.readouterr().out)
    assert f"2 file(s) under {agent_dir.resolve()} (agent_code_root=)" in line
    assert "Pin it" not in line
    derived = serve(repo)
    assert derived["agent_code_sha256"] != pinned["agent_code_sha256"]

    (repo / "tests" / "test_agent.py").write_text("def test_y():\n    pass\n")
    assert serve(repo, agent_code_root=agent_dir)["agent_code_sha256"] == \
        pinned["agent_code_sha256"]
    assert serve(repo)["agent_code_sha256"] != derived["agent_code_sha256"]


def test_the_environment_pins_it_by_the_same_name_the_node_sdk_reads(
    serve, repo, capsys, monkeypatch,
):
    """Mutation: read no environment variable -> red."""
    pinned = serve(repo, agent_code_root=repo / "agent")
    capsys.readouterr()
    monkeypatch.setenv("PERCEPTEYE_AGENT_CODE_ROOT", str(repo / "agent"))
    assert serve(repo)["agent_code_sha256"] == pinned["agent_code_sha256"]
    assert "(PERCEPTEYE_AGENT_CODE_ROOT)" in _code_line(capsys.readouterr().out)
    # The argument wins over the environment.
    whole = serve(repo, agent_code_root=repo)
    assert whole["agent_code_sha256"] != pinned["agent_code_sha256"]


def test_a_pinned_root_that_is_not_there_is_refused_before_anything_connects(
    serve, repo, monkeypatch,
):
    """Never replaced by a guess. Mutation: fall back to the derived root ->
    registration happens, red."""
    built = _FakeTransport.built
    with pytest.raises(ConfigurationError, match=r"agent_code_root= names .*does not exist"):
        serve(repo, agent_code_root=repo / "agnet")
    monkeypatch.setenv(AC.ROOT_ENV, str(repo / "gone"))
    with pytest.raises(ConfigurationError, match=r"PERCEPTEYE_AGENT_CODE_ROOT names"):
        serve(repo)
    assert _FakeTransport.built == built


def test_no_digest_is_said_with_its_reason(repo):
    """Mutation: return the reason-less AgentCode -> the line has no cause."""
    for p in (repo / "agent").iterdir():
        p.unlink()
    code = AC.agent_code(None, pinned=(repo / "agent", AC.ROOT_ARGUMENT))
    assert code.sha256 is None and code.reason == "no code file under it"
    assert re.search(r"no digest sent under .*\(no code file under it\)",
                     code.line())


def test_the_public_digest_function_keeps_its_answer(repo):
    """``agent_code_sha256`` is ``agent_code(...).sha256``: one digest."""
    from types import SimpleNamespace

    R = SimpleNamespace(_spec=None, resolved=None,
                        _command=[sys.executable, str(repo / "agent" / "serve.py")])
    assert AC.agent_code_sha256(R) == AC.agent_code(R).sha256
    assert AC.agent_code(R).root == repo.resolve()
