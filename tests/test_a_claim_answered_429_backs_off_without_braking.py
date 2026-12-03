"""A claim answered 429 is backpressure: no work now, come back after the
server's backoff.

Mission Control holds an agent's running episodes at what the serving
model's live load allows (``serving_backpressure``, 2026-12-03: τ³ af741d33
claimed 48 episodes against a KV pool measured for 32) and answers a claim
over that width 429 with a jittered ``Retry-After`` and the exact window as
``detail.poll_after_ms``. Before 0.6.2 the client slept inside the claim and
retried it in place four times, while the loop harvested nothing, and then
reported ``claim_failed``."""
from __future__ import annotations

import time

import httpx

from agent_flywheel._http import ControlPlaneClient
from agent_flywheel.transport import AttachTransport

ROLLOUT = {"rollout_id": "rl_1", "turn_input": "x", "llm_url": "http://g",
           "api_key": "k", "artifacts_dir": "rollouts/rl_1",
           "deadline_ts": time.time() + 600, "lease_token": "lt"}


def _transport(handler) -> AttachTransport:
    return AttachTransport(ControlPlaneClient(
        "https://cp.example.invalid", "pehk_test",
        client=httpx.Client(transport=httpx.MockTransport(handler))), "agent-1")


def test_a_429_claim_is_an_empty_batch_with_the_servers_window():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "4"}, json={
            "detail": {"error": "serving_at_width", "poll_after_ms": 3250}})

    start = time.monotonic()
    rollouts, poll_after = _transport(handler).claim(8)
    assert rollouts == [] and poll_after == 3250
    # Handed back at once: not slept on, not retried in place.
    assert len(calls) == 1 and time.monotonic() - start < 1.0


def test_without_a_body_window_the_retry_after_header_is_honoured_and_capped():
    def handler(request):
        return httpx.Response(429, headers={"Retry-After": "3600"}, text="slow down")

    assert _transport(handler).claim(1) == ([], 8000)


def test_work_after_backpressure_is_claimed_as_ever():
    answers = [httpx.Response(429, headers={"Retry-After": "1"}, json={}),
               httpx.Response(200, json={"rollouts": [ROLLOUT], "poll_after_ms": 1000})]
    tr = _transport(lambda request: answers.pop(0))
    assert tr.claim(1) == ([], 1000)
    rollouts, _ = tr.claim(1)
    assert [r.rollout_id for r in rollouts] == ["rl_1"]
