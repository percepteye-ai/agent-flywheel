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

THE RULE, one in both SDKs (``policy_calls.answered`` here, ``model-calls.js
answered`` in Node): a call is counted when it was ANSWERED below 400, and a
call answered 400 or above, or never answered (the connection failed, or the
rollout was cut first), is not counted and does not void the calls that were.
That is what the count is compared against: the control plane reconciles it
with the completions its gateway RECORDED for the rollout, and the gateway
records a completion only for a call it answered successfully -- an upstream
refusal is passed back as an error and stored nowhere. Withholding the whole
count for one refused call held a rollout out of training as
``llm_calls_unobserved`` when both counts would have agreed.

AT THE AGENT'S END the same rule holds. A call the agent started and did
not wait for (a thread or task it left running) was not answered when it
ended (:meth:`_Count.end`): it is not counted, does not void the rest, and
is NAMED -- the rollout carries an ``llm_calls_in_flight`` event
(:func:`in_flight_event`) saying how many. If the gateway goes on to answer
and record one, the counts disagree and the control plane holds the rollout
out on that; the event is what says why. Not named at the deadline cut,
whose stated termination already says calls were cut off.

THE COUNT OUTLIVES THE PROCESS. Every counted call replaces
``<trajectory dir>/policy_calls.json`` (:data:`COUNT_FILENAME`) with the
running count, atomically, so a child the parent kills at its deadline --
or that crashes, or loses its lease -- leaves the count it had reached, and
the parent reports it (:func:`read_persisted_count`). Only a rollout where
nothing was ever counted is reported without one.

A rollout with no counted call reports ``None``, never ``0``: a client this
module does not see would otherwise be reported as "made no calls". And the
rollout SAYS SO (:meth:`_Count.uncounted_event`): an ``llm_calls_uncounted``
event names the clients it counted on and every loaded model client
(:data:`MODEL_CLIENTS`) that sends through a stack none of them is, by name.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .outcomes import hosted_base_for

__all__ = ["COUNTED_CLIENTS", "COUNT_FILENAME", "IN_FLIGHT_EVENT",
           "MODEL_CLIENTS", "UNCOUNTED_EVENT", "answered",
           "count_policy_calls", "in_flight_event", "is_count_file",
           "read_persisted_count", "uncounted_event"]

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
#: The kind of the event a rollout carries when policy calls it started were
#: still in flight when the agent ended (:func:`in_flight_event`). The Node
#: SDK emits the same kind.
IN_FLIGHT_EVENT = "llm_calls_in_flight"
#: The file in a rollout's trajectory directory that holds the policy calls
#: counted so far, ``{"llm_call_count": <n>}``, replaced on every counted
#: call. The SDK's own bookkeeping, never collected as an artifact
#: (:func:`is_count_file`).
COUNT_FILENAME = "policy_calls.json"
#: Set on every wrapper this module installs, so "is this client counted"
#: is read off the client itself.
_MARK = "__percepteye_counts_policy_calls__"

_lock = threading.Lock()
#: llm_url prefix -> [count, hosted prefix, trajectory dir or None, calls in
#: flight, open]. Keyed by URL, not by context:
#: an agent's HTTP client may run on threads the rollout's context never
#: reaches, and every rollout has its own gateway URL.
_active: dict[str, list[Any]] = {}
_installed = 0
_originals: list[tuple[Any, str, Any]] = []
#: The modules of the :data:`COUNTED_CLIENTS` rows patched right now.
_patched: list[str] = []


def _norm(url: str) -> str:
    return url.rstrip("/") + "/"


#: A status as text, exactly as ``model-calls.js answered`` accepts one: an
#: optional sign and ASCII digits, inside JavaScript's ``\s`` (spelled out,
#: since Python's ``\s`` is a different set).
_JS_SPACE = "[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]*"
_STATUS_TEXT = re.compile(f"{_JS_SPACE}([+-]?[0-9]+){_JS_SPACE}")


def answered(status: Any) -> bool:
    """THE predicate a policy call is counted by: it was answered, below 400.
    A refusal (4xx, 5xx) served no completion, so the gateway recorded none
    and the count must not hold one; it does not void the calls that were
    answered. ``model-calls.js answered`` is the same rule in Node, and
    ``tests/test_policy_call_count_parity.py`` drives both."""
    if isinstance(status, bool):
        return False
    if isinstance(status, int):  # http.HTTPStatus included
        return status < 400
    if isinstance(status, float):
        return math.isfinite(status) and status < 400
    # A string is read only as Node reads one: optional sign, ASCII digits,
    # surrounding space. ``int()`` alone took ``"1_00"`` and non-ASCII
    # digits, which Node refuses -- two rules under one name.
    match = _STATUS_TEXT.fullmatch(status) if isinstance(status, str) else None
    return match is not None and int(match.group(1)) < 400


def _persist(directory: str, count: int) -> None:
    """Replace ``<directory>/policy_calls.json`` with ``count``, atomically:
    a process killed mid-write leaves the previous count, never half a file.
    Best effort -- the agent's call it is counting must never fail on it."""
    try:
        os.makedirs(directory, exist_ok=True)
        tmp = os.path.join(directory, f"{COUNT_FILENAME}.{os.getpid()}."
                                      f"{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"llm_call_count": count}, fh)
        os.replace(tmp, os.path.join(directory, COUNT_FILENAME))
    except OSError:
        pass


def read_persisted_count(trajectory_dir: str | os.PathLike[str]) -> int | None:
    """The policy calls a rollout's process had counted when it last wrote
    :data:`COUNT_FILENAME`, or None when it never wrote one (nothing was
    counted) or the file does not hold a positive integer. Read by the
    parent for a child that never answered: killed at its deadline, crashed,
    or killed on a lost lease."""
    try:
        with open(Path(trajectory_dir) / COUNT_FILENAME, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return None
    n = data.get("llm_call_count") if isinstance(data, dict) else None
    return n if type(n) is int and n > 0 else None


def is_count_file(name: str) -> bool:
    """Whether a trajectory file is :data:`COUNT_FILENAME` or one of its
    in-flight replacements: the SDK's bookkeeping, not the agent's work."""
    return name == COUNT_FILENAME or (
        name.startswith(f"{COUNT_FILENAME}.") and name.endswith(".tmp"))


def _start(method: Any, url: Any) -> list[Any] | None:
    """The slot of the rollout a policy call is being sent for, with the
    call counted as in flight in it; None when it is not a policy call."""
    if str(method).upper() != "POST":
        return None
    u = str(url)
    with _lock:
        for prefix, slot in _active.items():
            if u.startswith(prefix) and not (slot[1] and u.startswith(slot[1])):
                slot[3] += 1
                return slot
    return None


def _settle(slot: list[Any] | None, status: Any) -> None:
    """The call :func:`_start` opened in ``slot`` ended with ``status``
    (None: never answered). Counted when it was :func:`answered` and its
    rollout's block is still open; a call that ends after the agent ended
    was in flight at the end and is not counted."""
    if slot is None:
        return
    with _lock:
        slot[3] -= 1
        if slot[4] and answered(status):
            slot[0] += 1
            # Under the lock, so the file never goes backwards: two
            # threads' calls land in the order they were counted.
            if slot[2]:
                _persist(slot[2], slot[0])


def _patch(owner: Any, name: str, wrap: Any) -> None:
    orig = getattr(owner, name)
    _originals.append((owner, name, orig))
    wrapped = wrap(orig)
    setattr(wrapped, _MARK, True)
    setattr(owner, name, wrapped)


def _sync(orig: Any) -> Any:
    def send(self: Any, request: Any, *a: Any, **k: Any) -> Any:
        slot = _start(request.method, request.url)
        status = None
        try:
            resp = orig(self, request, *a, **k)
            status = resp.status_code
            return resp
        finally:
            _settle(slot, status)
    return send


def _async(orig: Any) -> Any:
    async def send(self: Any, request: Any, *a: Any, **k: Any) -> Any:
        slot = _start(request.method, request.url)
        status = None
        try:
            resp = await orig(self, request, *a, **k)
            status = resp.status_code
            return resp
        finally:
            _settle(slot, status)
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
    count (:meth:`_Count.uncounted_event`), a child that never answered and
    had written no count (:data:`COUNT_FILENAME`), and a command, whose
    clients the SDK cannot observe at all. ``counted_through`` names the client modules the count
    was taken on (empty when none was taken in this process); ``unobserved``
    names what sends through something the SDK cannot see."""
    event: dict[str, Any] = {"kind": UNCOUNTED_EVENT, "detail": detail[:500],
                             "counted_through": list(counted_through)}
    if unobserved:
        event["unobserved"] = list(unobserved)
    return event


def in_flight_event(in_flight: int) -> dict[str, Any]:
    """THE ``llm_calls_in_flight`` event: ``in_flight`` policy calls the
    rollout started were not answered when the agent ended, so they are not
    in ``llm_call_count`` and void nothing in it. Said because the gateway
    may still answer and record one, and the two counts then disagree.
    ``rollout.js inFlightEvent`` builds the same event in Node."""
    return {"kind": IN_FLIGHT_EVENT,
            "detail": (f"{in_flight} policy call(s) were still in flight when "
                       f"the agent ended; they are not in llm_call_count"),
            "in_flight": in_flight}


class _Count:
    """The live count for one rollout; :attr:`value` is final after exit."""

    def __init__(self, slot: list[Any], *, watched: bool = True) -> None:
        self._slot = slot
        self._watched = watched
        self._in_flight_at_end: int | None = None

    def end(self) -> None:
        """The agent ended (returned, raised, or was cut): from here no call
        is counted, and :attr:`in_flight` is the calls still open NOW. Taken
        before an async agent's loop cancels its leftover tasks, so a call
        it did not wait for is named rather than lost to the cancel.
        Idempotent: the first end is the agent's."""
        with _lock:
            if self._in_flight_at_end is None:
                self._slot[4] = False
                self._in_flight_at_end = self._slot[3]

    @property
    def value(self) -> int | None:
        with _lock:
            n = self._slot[0]
        return n or None

    @property
    def in_flight(self) -> int:
        """The policy calls sent for this rollout and not ended when the
        agent ended (:meth:`end`), or not ended yet before it has."""
        with _lock:
            if self._in_flight_at_end is not None:
                return self._in_flight_at_end
            return self._slot[3]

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
def count_policy_calls(llm_url: str | None,
                       persist_to: str | None = None) -> Iterator[_Count]:
    """Count answered policy requests to ``llm_url`` for the block's length,
    writing the running count to ``<persist_to>/policy_calls.json`` as each
    lands when ``persist_to`` (the rollout's trajectory directory) is given."""
    global _installed
    if not isinstance(llm_url, str) or not llm_url.strip():
        yield _Count([0, None, None, 0, False], watched=False)
        return
    prefix = _norm(llm_url)
    hosted = hosted_base_for(llm_url)
    slot: list[Any] = [0, _norm(hosted) if hosted else None, persist_to or None,
                       0, True]
    with _lock:
        _active[prefix] = slot
        if _installed == 0:
            _install()
        _installed += 1
    try:
        yield _Count(slot)
    finally:
        with _lock:
            # Closed: a call still in flight ends after the agent did, and
            # is not counted (THE RULE: it was not answered by the end).
            slot[4] = False
            _active.pop(prefix, None)
            _installed -= 1
            if _installed == 0:
                _uninstall()
