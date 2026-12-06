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
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import shlex
from collections.abc import Iterable
from pathlib import Path
from typing import Any

__all__ = [
    "CODE_SUFFIXES", "MAX_BYTES", "MAX_FILES", "PROJECT_MARKERS",
    "PRUNED_DIRS", "SCHEMA", "agent_code_sha256", "digest_tree",
    "entrypoint_file", "project_root",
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
    file = file.resolve()
    here = file.parent
    if here.name in _INSTALLED:
        return file             # a single installed module: itself
    for d in (here, *here.parents):
        if d.parent.name in _INSTALLED:
            return d
        if any((d / m).exists() for m in PROJECT_MARKERS):
            return d
    return here


def _pruned(d: Path, excluded: set[Path]) -> bool:
    return (d.name in PRUNED_DIRS or d.name.startswith(".")
            or (d / "pyvenv.cfg").exists() or d.resolve() in excluded)


def digest_tree(root: Path, *, exclude: Iterable[Path] = ()) -> str | None:
    """THE digest of ``root``'s code (see the module docstring), or None
    beyond the bounds."""
    root = root.resolve()
    if root.is_file():
        data = root.read_bytes()
        files0 = [[root.name, hashlib.sha256(data).hexdigest()]]
        return hashlib.sha256(json.dumps(
            {"schema": SCHEMA, "files": files0}, sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest()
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
            if len(files) > MAX_FILES or total > MAX_BYTES:
                return None
    if not files:
        return None
    files.sort()
    blob = json.dumps({"schema": SCHEMA, "files": files},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def agent_code_sha256(runner: Any, *, exclude: Iterable[Path] = ()) -> str | None:
    """The digest of the code of the agent ``runner`` serves, or None (see
    the module docstring). Never raises: a digest that cannot be taken is
    no digest."""
    try:
        file = entrypoint_file(
            spec=getattr(runner, "_spec", None),
            command=getattr(runner, "_command", None),
            obj=(runner.resolved.fn if getattr(runner, "resolved", None) is not None
                 else None))
        if file is None:
            return None
        return digest_tree(project_root(file), exclude=exclude)
    except (OSError, ValueError):
        return None
