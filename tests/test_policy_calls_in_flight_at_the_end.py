"""A policy call still in flight when the agent ends is not counted, voids
nothing, and is NAMED on the rollout.

The control plane reconciles ``llm_call_count`` with the completions its
gateway recorded, and a call the agent did not wait for was not answered by
the time it ended. Both SDKs now apply one rule at the agent's end, the one
they apply at the deadline cut: count the calls answered, leave out the ones
still open without voiding the rest, and say how many there were
(``llm_calls_in_flight``). The cross-SDK half is
``test_policy_call_count_parity.py``; these drive the real in-process runner
against a real local gateway.
"""
from __future__ import annotations

import asyncio
import http.server
import threading
import time

import httpx
import pytest

from agent_flywheel import RolloutOutput, RolloutRequest
from agent_flywheel import runner as R
from agent_flywheel.entrypoint import resolve_entrypoint
from agent_flywheel.policy_calls import (
    IN_FLIGHT_EVENT,
    UNCOUNTED_EVENT,
    count_policy_calls,
    in_flight_event,
)

#: Released once per ``/slow/`` request the gateway RECEIVED.
_ARRIVED = threading.Semaphore(0)
_SLOW_S = 1.0


class _Gateway(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if "/drop/" in self.path:
            self.close_connection = True
            return
        if "/slow/" in self.path:
            _ARRIVED.release()
            time.sleep(_SLOW_S)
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


def _req(gateway: str, tmp_path, rid: str) -> RolloutRequest:
    return RolloutRequest(
        rollout_id=rid, turn_input="go",
        llm_url=f"{gateway}/llm/v1/rollouts/{rid}", api_key="perk_x",
        artifacts_dir=str(tmp_path), deadline_ts=time.time() + 60)


def _kinds(out: RolloutOutput) -> list[str]:
    return [e.get("kind") for e in out.events]


def _run(agent, gateway, tmp_path, rid, *, timeout_s=10.0) -> RolloutOutput:
    return R.run_rollout_in_process(
        resolve_entrypoint(agent, input_shape="text"), _req(gateway, tmp_path, rid),
        trajectory_dir=str(tmp_path / rid), timeout_s=timeout_s)


def test_a_sync_agent_that_returns_with_a_call_in_flight(gateway, tmp_path):
    """Mutations: emit no event for ``in_flight`` -> no
    llm_calls_in_flight, red; count a call at its start -> 4, red."""
    threads: list[threading.Thread] = []

    def agent(_t: str) -> str:
        llm = f"{gateway}/llm/v1/rollouts/rl_sync"
        with httpx.Client() as client:
            client.post(f"{llm}/chat/completions", json={})
            client.post(f"{llm}/fail/chat/completions", json={})
            client.post(f"{llm}/chat/completions", json={})
        thread = threading.Thread(target=lambda: httpx.post(
            f"{llm}/slow/chat/completions", json={}), daemon=True)
        thread.start()
        threads.append(thread)
        assert _ARRIVED.acquire(timeout=10)
        return "done"

    out = _run(agent, gateway, tmp_path, "rl_sync")
    for thread in threads:
        thread.join(timeout=10)
    assert out.llm_call_count == 2
    assert _kinds(out) == [IN_FLIGHT_EVENT]
    assert out.events[0] == in_flight_event(1)
    assert out.to_wire()["events"] == [in_flight_event(1)]


def test_an_async_agent_that_returns_with_a_task_in_flight(gateway, tmp_path):
    """The loop cancels the task the agent left running as it closes; the
    end is read BEFORE that, so the call is named, not lost to the cancel.
    Mutation: drop ``on_end`` -> the cancel settles it first, no event,
    red."""
    async def agent(_t: str) -> str:
        llm = f"{gateway}/llm/v1/rollouts/rl_async"
        client = httpx.AsyncClient()
        await client.post(f"{llm}/chat/completions", json={})
        task = asyncio.ensure_future(client.post(f"{llm}/slow/chat/completions", json={}))
        _ = task
        while not _ARRIVED.acquire(blocking=False):
            await asyncio.sleep(0.01)
        return "done"

    out = _run(agent, gateway, tmp_path, "rl_async")
    assert out.llm_call_count == 1
    assert _kinds(out) == [IN_FLIGHT_EVENT]


def test_an_agent_that_raises_with_a_call_in_flight_is_named_too(gateway, tmp_path):
    """Its end is an end (Node's ``agent_end`` with ``success: false``)."""
    def agent(_t: str) -> str:
        llm = f"{gateway}/llm/v1/rollouts/rl_raises"
        httpx.post(f"{llm}/chat/completions", json={})
        threading.Thread(target=lambda: httpx.post(
            f"{llm}/slow/chat/completions", json={}), daemon=True).start()
        assert _ARRIVED.acquire(timeout=10)
        raise RuntimeError("boom")

    out = _run(agent, gateway, tmp_path, "rl_raises")
    assert out.exclusion_reason == "entrypoint_error"
    assert out.llm_call_count == 1
    assert _kinds(out) == [IN_FLIGHT_EVENT]


def test_an_async_agent_that_raises_with_a_task_in_flight_is_named_too(
        gateway, tmp_path):
    """An async end is an end whether it returns or raises. Mutation: run
    ``on_end`` only on a return -> the loop's cancel settles the task
    first, no event, red."""
    async def agent(_t: str) -> str:
        llm = f"{gateway}/llm/v1/rollouts/rl_async_raises"
        client = httpx.AsyncClient()
        await client.post(f"{llm}/chat/completions", json={})
        task = asyncio.ensure_future(client.post(f"{llm}/slow/chat/completions", json={}))
        _ = task
        while not _ARRIVED.acquire(blocking=False):
            await asyncio.sleep(0.01)
        raise RuntimeError("boom")

    out = _run(agent, gateway, tmp_path, "rl_async_raises")
    assert out.exclusion_reason == "entrypoint_error"
    assert out.llm_call_count == 1
    assert _kinds(out) == [IN_FLIGHT_EVENT]


def test_an_async_call_that_failed_is_not_in_flight(gateway, tmp_path):
    """A call that ended without an answer (the gateway hung up) ended: it
    is neither counted nor named. Mutation: settle an async call only when
    it returns -> it stays open, a false llm_calls_in_flight, red."""
    async def agent(_t: str) -> str:
        llm = f"{gateway}/llm/v1/rollouts/rl_async_drop"
        async with httpx.AsyncClient() as client:
            await client.post(f"{llm}/chat/completions", json={})
            with pytest.raises(httpx.HTTPError):
                await client.post(f"{llm}/drop/chat/completions", json={})
        return "done"

    out = _run(agent, gateway, tmp_path, "rl_async_drop")
    assert out.llm_call_count == 1
    assert out.events == []


def test_nothing_answered_and_a_call_in_flight_says_both_in_nodes_order(
        gateway, tmp_path):
    """No count says why, then the open call is named: the order Node's
    ``rollout.js endEvents`` gives. Mutation: name the open call first ->
    order, red."""
    def agent(_t: str) -> str:
        llm = f"{gateway}/llm/v1/rollouts/rl_only_open"
        threading.Thread(target=lambda: httpx.post(
            f"{llm}/slow/chat/completions", json={}), daemon=True).start()
        assert _ARRIVED.acquire(timeout=10)
        return "done"

    out = _run(agent, gateway, tmp_path, "rl_only_open")
    assert out.llm_call_count is None
    assert _kinds(out) == [UNCOUNTED_EVENT, IN_FLIGHT_EVENT]
    assert out.events[1] == in_flight_event(1)
    time.sleep(_SLOW_S)  # let the agent's thread finish its call


def test_the_cut_counts_what_was_answered_and_names_nothing(gateway, tmp_path):
    """A call in flight is what a cut leaves; the cut is the rollout's
    stated termination. Mutation: emit at the cut too -> the event, red."""
    def agent(_t: str) -> str:
        llm = f"{gateway}/llm/v1/rollouts/rl_cut"
        httpx.post(f"{llm}/chat/completions", json={})
        httpx.post(f"{llm}/slow/chat/completions", json={})
        return "late"

    out = _run(agent, gateway, tmp_path, "rl_cut", timeout_s=0.5)
    assert _ARRIVED.acquire(timeout=10)
    assert out.exclusion_reason == "deadline_exceeded"
    assert out.llm_call_count == 1
    assert IN_FLIGHT_EVENT not in _kinds(out)
    time.sleep(_SLOW_S)  # let the cut agent's thread finish its call


def test_an_agent_that_waited_for_every_call_says_nothing(gateway, tmp_path):
    def agent(_t: str) -> str:
        httpx.post(f"{gateway}/llm/v1/rollouts/rl_clean/chat/completions", json={})
        return "done"

    out = _run(agent, gateway, tmp_path, "rl_clean")
    assert out.llm_call_count == 1
    assert out.events == []


def test_a_call_ending_after_the_end_is_not_counted(gateway):
    """The end closes the count: a call answered after it was in flight at
    the end, and stays out of the number already reported. Mutation: keep
    counting after ``end`` -> 2, red."""
    llm = f"{gateway}/llm/v1/rollouts/rl_after"
    with count_policy_calls(llm) as counted:
        httpx.post(f"{llm}/chat/completions", json={})
        thread = threading.Thread(target=lambda: httpx.post(
            f"{llm}/slow/chat/completions", json={}), daemon=True)
        thread.start()
        assert _ARRIVED.acquire(timeout=10)
        counted.end()
        thread.join(timeout=10)
        assert counted.value == 1
        assert counted.in_flight == 1
        counted.end()  # idempotent: the first end is the agent's
        assert counted.in_flight == 1
