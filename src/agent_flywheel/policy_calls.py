"""Count the policy model calls a rollout makes, from inside the agent's process.

Mission Control holds a rollout out of training unless two independent counts
of its policy calls agree: the one its gateway observed, and the one the agent
side REPORTS. An agent that returns a
``RolloutOutput`` without ``llm_call_count`` -- almost every agent, since
nothing in its own code knows the number -- was therefore excluded on every
rollout as ``llm_calls_unobserved``, however clean its traffic (τ³ banking,
2026-11-11: 384 + 29 rollouts, all excluded, observed 3-28 calls each).

The SDK owns this number, not the customer: while a rollout runs, every HTTP
request the process completes to that rollout's policy URL is counted at the
client. It is the client-side half of the reconciliation -- a completion the
gateway failed to capture, or captured twice, now disagrees with it.

Counted: a request whose URL is under the rollout's ``llm_url`` and NOT under
its auxiliary route (``hosted_base_for``: user simulators and judges are not
the policy), that got a response below 400. Clients covered
(:data:`COUNTED_CLIENTS`): ``httpx`` and ``httpx2`` (sync and async) and
``requests``. The OpenAI and Anthropic SDKs send through one of the first two
-- ``openai`` 3.x and ``anthropic`` 2.x through ``httpx2``, earlier releases
and LiteLLM through ``httpx`` -- so both are patched wherever they are
importable. ``httpx2`` was not, and every rollout of an agent on ``openai``
3.x reported no count and was held out of training as
``llm_calls_unobserved`` while nothing anywhere said why.

A rollout with no counted call reports ``None``, never ``0``: a client this
module does not see would otherwise be reported as "made no calls". And the
rollout SAYS SO (:meth:`_Count.uncounted_event`): an ``llm_calls_uncounted``
event names the clients it counted on and every loaded model client
(:data:`MODEL_CLIENTS`) that sends through a stack none of them is, by name.
"""
from __future__ import annotations

import sys
import threading
import types
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .outcomes import hosted_base_for

__all__ = ["COUNTED_CLIENTS", "MODEL_CLIENTS", "UNCOUNTED_EVENT",
           "count_policy_calls", "uncounted_event"]

#: THE clients counted, as ``(module, class, is_async)``: every HTTP client
#: the supported model clients send through. The installer patches this
#: table and nothing else, and the statement a rollout makes about its count
#: names the modules of the rows it patched -- one list for both.
COUNTED_CLIENTS: tuple[tuple[str, str, bool], ...] = (
    ("httpx", "Client", False),
    ("httpx", "AsyncClient", True),
    ("httpx2", "Client", False),
    ("httpx2", "AsyncClient", True),
    ("requests", "Session", False),
)
#: The model clients whose HTTP stack is checked when a rollout states its
#: count: a loaded one whose ``_base_client`` sends through a client module
#: none of :data:`COUNTED_CLIENTS` patched is named on the rollout.
MODEL_CLIENTS: tuple[str, ...] = ("openai", "anthropic")
#: The kind of the event a rollout carries when its count is missing or
#: cannot cover every model client loaded. The Node SDK emits the same kind.
UNCOUNTED_EVENT = "llm_calls_uncounted"
#: Set on every wrapper this module installs, so "is this client counted"
#: is read off the client itself.
_MARK = "__percepteye_counts_policy_calls__"

_lock = threading.Lock()
#: llm_url prefix -> [count, hosted prefix]. Keyed by URL, not by context:
#: an agent's HTTP client may run on threads the rollout's context never
#: reaches, and every rollout has its own gateway URL.
_active: dict[str, list[Any]] = {}
_installed = 0
_originals: list[tuple[Any, str, Any]] = []
#: The modules of the :data:`COUNTED_CLIENTS` rows patched right now.
_patched: list[str] = []


def _norm(url: str) -> str:
    return url.rstrip("/") + "/"


def _note(method: Any, url: Any, status: Any) -> None:
    if str(method).upper() != "POST":
        return
    try:
        if int(status) >= 400:
            return
    except (TypeError, ValueError):
        return
    u = str(url)
    with _lock:
        for prefix, slot in _active.items():
            if u.startswith(prefix) and not (slot[1] and u.startswith(slot[1])):
                slot[0] += 1
                return


def _patch(owner: Any, name: str, wrap: Any) -> None:
    orig = getattr(owner, name)
    _originals.append((owner, name, orig))
    wrapped = wrap(orig)
    setattr(wrapped, _MARK, True)
    setattr(owner, name, wrapped)


def _sync(orig: Any) -> Any:
    def send(self: Any, request: Any, *a: Any, **k: Any) -> Any:
        resp = orig(self, request, *a, **k)
        _note(request.method, request.url, resp.status_code)
        return resp
    return send


def _async(orig: Any) -> Any:
    async def send(self: Any, request: Any, *a: Any, **k: Any) -> Any:
        resp = await orig(self, request, *a, **k)
        _note(request.method, request.url, resp.status_code)
        return resp
    return send


def _install() -> None:
    """Patch ``send`` on every row of :data:`COUNTED_CLIENTS` whose module
    is importable. Imported here, not only when already loaded: an agent may
    import its client after the rollout starts."""
    import importlib

    for module, cls, is_async in COUNTED_CLIENTS:
        try:
            owner = getattr(importlib.import_module(module), cls)
        except (ImportError, AttributeError):
            continue
        _patch(owner, "send", _async if is_async else _sync)
        if module not in _patched:
            _patched.append(module)


def _uninstall() -> None:
    while _originals:
        owner, name, orig = _originals.pop()
        setattr(owner, name, orig)
    _patched.clear()


def _counted_modules() -> list[str]:
    """The modules whose clients are counted right now, in table order."""
    with _lock:
        return list(_patched)


def _unobserved_clients() -> list[str]:
    """``"<model client> (<module>)"`` for every loaded model client
    (:data:`MODEL_CLIENTS`) whose base client holds an HTTP client module --
    one with a ``Client`` class that has ``send`` -- that is not counted."""
    found: set[str] = set()
    for client in MODEL_CLIENTS:
        base = sys.modules.get(f"{client}._base_client")
        if base is None:
            continue
        for value in list(vars(base).values()):
            if not isinstance(value, types.ModuleType):
                continue
            klass = getattr(value, "Client", None)
            send = getattr(klass, "send", None) if isinstance(klass, type) else None
            if callable(send) and not getattr(send, _MARK, False):
                found.add(f"{client} ({value.__name__})")
    return sorted(found)


def uncounted_event(detail: str, *, counted_through: list[str],
                    unobserved: list[str] | None = None) -> dict[str, Any]:
    """THE ``llm_calls_uncounted`` event, built in one place for every path
    that reports a rollout without the SDK's whole count: the in-process
    count (:meth:`_Count.uncounted_event`), a child the parent had to kill
    (its count died with it), and a command, whose clients the SDK cannot
    observe at all. ``counted_through`` names the client modules the count
    was taken on (empty when none was taken in this process); ``unobserved``
    names what sends through something the SDK cannot see."""
    event: dict[str, Any] = {"kind": UNCOUNTED_EVENT, "detail": detail[:500],
                             "counted_through": list(counted_through)}
    if unobserved:
        event["unobserved"] = list(unobserved)
    return event


class _Count:
    """The live count for one rollout; :attr:`value` is final after exit."""

    def __init__(self, slot: list[Any], *, watched: bool = True) -> None:
        self._slot = slot
        self._watched = watched

    @property
    def value(self) -> int | None:
        with _lock:
            n = self._slot[0]
        return n or None

    def uncounted_event(self) -> dict[str, Any] | None:
        """What the rollout says about a count this module could not give
        it whole, or None when there is nothing to say: no call counted,
        or a loaded model client sending through a client none of
        :data:`COUNTED_CLIENTS` is. Read INSIDE the block -- outside it the
        clients are no longer patched and every one reads as unobserved."""
        if not self._watched:
            return None
        counted = _counted_modules()
        unobserved = _unobserved_clients()
        value = self.value
        if value is not None and not unobserved:
            return None
        through = ", ".join(counted) or "no HTTP client (none is importable)"
        if value is None:
            detail = (f"no policy call to this rollout's model URL was counted "
                      f"through {through}")
        else:
            detail = (f"{value} policy call(s) were counted through {through}, "
                      f"which is not every client this process loaded")
        if unobserved:
            detail += (f"; {', '.join(unobserved)} sends through a client the "
                       f"SDK cannot observe, so its calls are not in the count")
        return uncounted_event(detail, counted_through=counted,
                               unobserved=unobserved)


@contextmanager
def count_policy_calls(llm_url: str | None) -> Iterator[_Count]:
    """Count completed policy requests to ``llm_url`` for the block's length."""
    global _installed
    if not isinstance(llm_url, str) or not llm_url.strip():
        yield _Count([0, None], watched=False)
        return
    prefix = _norm(llm_url)
    hosted = hosted_base_for(llm_url)
    slot: list[Any] = [0, _norm(hosted) if hosted else None]
    with _lock:
        _active[prefix] = slot
        if _installed == 0:
            _install()
        _installed += 1
    try:
        yield _Count(slot)
    finally:
        with _lock:
            _active.pop(prefix, None)
            _installed -= 1
            if _installed == 0:
                _uninstall()
