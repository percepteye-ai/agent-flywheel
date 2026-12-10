"""The agent's OWN code, digested: what a measurement of it is a measurement of.

Mission Control keys a paid measurement on what the agent IS. Its prompt,
tools and model come from its description (``discovered_agent``); what that
cannot see is the orchestration code around them. The SDK's execution digest
(``RolloutRunner.execution_sha256``) covers that code only together with the
SDK release and the serving concurrency, so the same agent served by a
bug-fix SDK looked like another one (tau3 de45f949, 2026-12-04).

:func:`agent_code_sha256` hashes the agent's entrypoint module tree and
nothing else:

* the ROOT is the project holding the entrypoint: the nearest directory, from
  the entrypoint's file up, that carries a project marker
  (:data:`PROJECT_MARKERS`), or the installed package directory when the
  entrypoint lives in ``site-packages`` / ``node_modules``;
* the FILES are its source code and prompt templates (:data:`CODE_SUFFIXES`).
  Data, configuration and dependency manifests stay out (a manifest pins the
  SDK release), and so does every directory of installed code, environments,
  caches and the SDK's own package (:data:`PRUNED_DIRS`);
* the digest is the sha256 of ``{"schema", "files": [[relative path, sha256
  of its bytes], ...]}``, sorted, compact JSON: the Node SDK computes the
  same value for the same tree.

``None`` when the entrypoint's file cannot be found (a command running a
binary, an object built in an interactive session) or the tree is beyond
:data:`MAX_FILES` / :data:`MAX_BYTES`: no digest is sent, and Mission Control
keys the agent by its description alone, as before.

THE ROOT IS SAID, AND CAN BE PINNED. When the agent lives in a subdirectory of
a repository with no marker of its own (the usual layout), the nearest marker
is the repository's ``.git``: its tests and data scripts are digested as the
agent's code, and editing one is another agent. :func:`agent_code` returns the
root it digested, how many files and how the root was decided, and
``serve()`` prints that in one line at registration (:meth:`AgentCode.line`).
The customer pins the root with ``serve(agent_code_root=...)`` or
:data:`ROOT_ENV`, which the Node SDK reads by the same name
(:func:`pinned_code_root`); a pinned root that is not there is refused at
startup, never replaced by a guess.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ConfigurationError

__all__ = [
    "CODE_SUFFIXES", "MAX_BYTES", "MAX_FILES", "PROJECT_MARKERS",
    "PRUNED_DIRS", "ROOT_ENV", "SCHEMA", "AgentCode", "agent_code",
    "agent_code_sha256", "digest_tree", "entrypoint_file", "pinned_code_root",
    "project_root",
]

SCHEMA = "percepteye.agent_code/v1"
PROJECT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", "package.json", ".git")
CODE_SUFFIXES = frozenset({
    ".py", ".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".tsx", ".jsx",
    ".j2", ".jinja", ".jinja2", ".prompt",
})
PRUNED_DIRS = frozenset({
    "__pycache__", "node_modules", "site-packages", "dist-packages", "venv",
    "env", "build", "dist", "agent_flywheel", "agent-flywheel",
})
_INSTALLED = frozenset({"site-packages", "dist-packages", "node_modules"})
MAX_FILES = 20_000
MAX_BYTES = 256 * 1024 * 1024
#: The environment's pin of the agent's code root, read when
#: ``serve(agent_code_root=)`` names none. One name in both SDKs.
ROOT_ENV = "PERCEPTEYE_AGENT_CODE_ROOT"
#: What the root a customer pinned through the argument is decided by.
ROOT_ARGUMENT = "agent_code_root="


@dataclass(frozen=True)
class AgentCode:
    """What registration says the agent's code is: the digest, the tree it
    covers, how many files it hashed, and how that tree was decided.

    ``sha256`` is None when no digest could be taken, and ``reason`` then
    says why. ``decided_by`` names the pin (:data:`ROOT_ARGUMENT` or
    :data:`ROOT_ENV`) or the rule that found the root."""

    sha256: str | None
    root: Path | None
    files: int
    decided_by: str
    reason: str | None = None

    @property
    def pinned(self) -> bool:
        return self.decided_by in (ROOT_ARGUMENT, ROOT_ENV)

    def line(self) -> str:
        """The one line ``serve()`` prints at registration."""
        pin = ("" if self.pinned else
               f" Pin it with {ROOT_ARGUMENT} or {ROOT_ENV}.")
        if self.sha256 is None:
            where = f" under {self.root}" if self.root is not None else ""
            return (f"[percepteye] agent code: no digest sent{where} "
                    f"({self.reason}); measurements of this agent are keyed "
                    f"by its description alone.{pin}")
        return (f"[percepteye] agent code: {self.files} file(s) under "
                f"{self.root} ({self.decided_by}), digested as "
                f"agent_code_sha256 {self.sha256[:12]}.{pin}")


def _module_file(module: str) -> Path | None:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    origin = getattr(spec, "origin", None) if spec is not None else None
    return Path(origin) if origin and os.path.isfile(origin) else None


def _source_file(obj: Any) -> Path | None:
    target = obj
    for _ in range(3):
        try:
            found = inspect.getsourcefile(target)
        except TypeError:
            found = None
        if found and os.path.isfile(found):
            return Path(found)
        target = getattr(target, "__func__", None) or type(target)
    return None


def entrypoint_file(*, spec: str | None = None, command: Iterable[str] | None = None,
                    obj: Any = None) -> Path | None:
    """The file the agent's entrypoint is defined in: an import spec's
    module, a command's script (or ``-m`` module), a built object's source."""
    if spec:
        return _module_file(spec.split(":", 1)[0])
    if command:
        argv = list(command) if not isinstance(command, str) else shlex.split(command)
        for i, tok in enumerate(argv):
            if tok == "-m" and i + 1 < len(argv):
                return _module_file(argv[i + 1])
            if Path(tok).suffix in CODE_SUFFIXES and os.path.isfile(tok):
                return Path(tok)
        return None
    if obj is not None:
        return _source_file(obj)
    return None


def project_root(file: Path) -> Path:
    """The tree the agent's code is: the nearest ancestor with a project
    marker, or the installed package's own directory (or, for a single
    installed module, the file itself)."""
    return _project_root(file)[0]


def _project_root(file: Path) -> tuple[Path, str]:
    """:func:`project_root`, and the rule that found it, in words."""
    file = file.resolve()
    here = file.parent
    if here.name in _INSTALLED:
        return file, "an installed module"  # a single installed module: itself
    for d in (here, *here.parents):
        if d.parent.name in _INSTALLED:
            return d, "an installed package"
        found = next((m for m in PROJECT_MARKERS if (d / m).exists()), None)
        if found is not None:
            return d, f"the nearest directory above the entrypoint holding {found}"
    return here, "the entrypoint's directory: no project marker above it"


def _pruned(d: Path, excluded: set[Path]) -> bool:
    return (d.name in PRUNED_DIRS or d.name.startswith(".")
            or (d / "pyvenv.cfg").exists() or d.resolve() in excluded)


def digest_tree(root: Path, *, exclude: Iterable[Path] = ()) -> str | None:
    """THE digest of ``root``'s code (see the module docstring), or None
    beyond the bounds."""
    return _digest(root, exclude=exclude)[0]


def _digest(root: Path, *, exclude: Iterable[Path] = ()
            ) -> tuple[str | None, int, str | None]:
    """``(digest, files hashed, why there is none)``: :func:`digest_tree`
    with the count and the cause it used to keep to itself."""
    root = root.resolve()
    if root.is_file():
        data = root.read_bytes()
        files0 = [[root.name, hashlib.sha256(data).hexdigest()]]
        return hashlib.sha256(json.dumps(
            {"schema": SCHEMA, "files": files0}, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest(), 1, None
    # The SDK's own package is ``agent_flywheel`` wherever it is installed or
    # vendored: PRUNED_DIRS keeps it out by name.
    excluded = {Path(p).resolve() for p in exclude}
    files: list[list[str]] = []
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(n for n in dirnames if not _pruned(here / n, excluded))
        for name in sorted(filenames):
            path = here / name
            # A link is skipped, as the Node SDK's walk skips it: one value
            # for one tree in both SDKs.
            if (path.suffix not in CODE_SUFFIXES or path.is_symlink()
                    or not path.is_file()):
                continue
            data = path.read_bytes()
            total += len(data)
            files.append([path.relative_to(root).as_posix(),
                          hashlib.sha256(data).hexdigest()])
            if len(files) > MAX_FILES:
                return None, len(files), f"more than {MAX_FILES} code files"
            if total > MAX_BYTES:
                return None, len(files), (
                    f"more than {MAX_BYTES // (1024 * 1024)} MiB of code")
    if not files:
        return None, 0, "no code file under it"
    files.sort()
    blob = json.dumps({"schema": SCHEMA, "files": files},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest(), len(files), None


def pinned_code_root(argument: str | os.PathLike[str] | None = None,
                     ) -> tuple[Path, str] | None:
    """The root the customer pinned, and what pinned it: ``argument``
    (``serve(agent_code_root=)``), else :data:`ROOT_ENV`; None when neither
    names one. A relative path is read from the working directory.

    A pinned root that is not there raises :class:`ConfigurationError`
    naming it: the customer said which code is the agent, and a digest of
    some other tree -- or none -- would be a different statement."""
    named, by = argument, ROOT_ARGUMENT
    if named is None or not str(named).strip():
        named, by = os.environ.get(ROOT_ENV), ROOT_ENV
    if named is None or not str(named).strip():
        return None
    path = Path(str(named).strip()).expanduser().resolve()
    if not path.exists():
        raise ConfigurationError(
            f"{by} names {path}, which does not exist: it pins the tree whose "
            f"code is this agent's (agent_code_sha256). Name the agent's own "
            f"directory, or unset it to use the nearest project marker.")
    return path, by


def agent_code(runner: Any, *, pinned: tuple[Path, str] | None = None,
               exclude: Iterable[Path] = ()) -> AgentCode:
    """What the code of the agent ``runner`` serves is (see the module
    docstring): the pinned root when there is one (:func:`pinned_code_root`),
    else the project holding the entrypoint. Never raises: a digest that
    cannot be taken is no digest, with its reason."""
    if pinned is not None:
        root, by = pinned
    else:
        try:
            file = entrypoint_file(
                spec=getattr(runner, "_spec", None),
                command=getattr(runner, "_command", None),
                obj=(runner.resolved.fn
                     if getattr(runner, "resolved", None) is not None else None))
        except (OSError, ValueError):
            file = None
        if file is None:
            return AgentCode(None, None, 0, "no entrypoint file",
                             reason="the entrypoint's source file cannot be found")
        try:
            root, by = _project_root(file)
        except (OSError, ValueError) as exc:
            return AgentCode(None, None, 0, "no root", reason=str(exc))
    try:
        sha, files, why = _digest(root, exclude=exclude)
    except (OSError, ValueError) as exc:
        return AgentCode(None, root, 0, by, reason=f"unreadable: {exc}")
    return AgentCode(sha, root, files, by, reason=why)


def agent_code_sha256(runner: Any, *, exclude: Iterable[Path] = ()) -> str | None:
    """The digest of the code of the agent ``runner`` serves, or None: the
    ``sha256`` of :func:`agent_code`, under the environment's pin
    (:data:`ROOT_ENV`) when it names one. Never raises."""
    try:
        pinned = pinned_code_root(None)
    except ConfigurationError:
        return None
    return agent_code(runner, pinned=pinned, exclude=exclude).sha256
