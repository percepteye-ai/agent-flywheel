"""The SDK counts policy calls on ``httpx2`` too, and a rollout whose count
it cannot give whole SAYS SO by name.

``openai`` 3.x and ``anthropic`` 2.x send through ``httpx2``. Only ``httpx``
and ``requests`` were patched, so every rollout of an agent on those clients
reported no ``llm_call_count`` and was held out of training as
``llm_calls_unobserved`` -- and the rollout carried nothing saying why.
These drive the real clients against a local gateway through the real
runner."""
from __future__ import annotations

import asyncio
import http.server
import json
import sys
import threading
import time
import types

import pytest

from agent_flywheel import policy_calls
from agent_flywheel.contract import RolloutOutput, RolloutRequest
from agent_flywheel.entrypoint import resolve_entrypoint
from agent_flywheel.runner import run_rollout_in_process

httpx2 = pytest.importorskip("httpx2")

_CHAT = {
    "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hi"}}],
}
_MESSAGE = {
    "id": "m1", "type": "message", "role": "assistant", "model": "m",
    "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
    "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
}


class _Gateway(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.dumps(_MESSAGE if self.path.endswith("/messages")
                          else _CHAT).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a: object) -> None:
        pass


@pytest.fixture()
def llm():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/llm/v1/rollouts/r1"
    srv.shutdown()


def _run(agent, llm_url: str, tmp_path) -> RolloutOutput:
    req = RolloutRequest(
        rollout_id="r1", turn_input="go", llm_url=llm_url, api_key="perk_x",
        artifacts_dir=str(tmp_path), deadline_ts=time.time() + 60,
    )
    return run_rollout_in_process(
        resolve_entrypoint(agent, input_shape="text"), req,
        trajectory_dir=str(tmp_path), timeout_s=30.0)


def _uncounted(out: RolloutOutput) -> list[dict]:
    return [e for e in out.events if e.get("kind") == "llm_calls_uncounted"]


def test_httpx2_sync_and_async_calls_are_counted(llm, tmp_path):
    """Mutation: drop the httpx2 rows from COUNTED_CLIENTS -> None, red."""
    def agent(_text: str) -> str:
        with httpx2.Client() as c:
            c.post(f"{llm}/chat/completions", json={})
            c.post(f"{llm}/hosted/judge/chat/completions", json={})  # aux

        async def _a() -> None:
            async with httpx2.AsyncClient() as c:
                await c.post(f"{llm}/chat/completions", json={})
        asyncio.run(_a())
        return "done"

    out = _run(agent, llm, tmp_path)
    assert out.llm_call_count == 2
    assert _uncounted(out) == []


def test_the_openai_client_that_rides_httpx2_is_counted(llm, tmp_path):
    openai = pytest.importorskip("openai")

    def agent(_text: str) -> str:
        client = openai.OpenAI(base_url=llm, api_key="k", max_retries=0)
        r = client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "hi"}])
        client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": "again"}])
        return r.choices[0].message.content

    out = _run(agent, llm, tmp_path)
    assert out.final_text == "hi"
    assert out.llm_call_count == 2
    assert _uncounted(out) == []


def test_the_anthropic_client_is_counted(llm, tmp_path):
    anthropic = pytest.importorskip("anthropic")

    def agent(_text: str) -> str:
        client = anthropic.Anthropic(base_url=llm, api_key="k", max_retries=0)
        r = client.messages.create(
            model="m", max_tokens=8, messages=[{"role": "user", "content": "hi"}])
        return r.content[0].text

    out = _run(agent, llm, tmp_path)
    assert out.llm_call_count == 1
    assert _uncounted(out) == []


def test_no_counted_call_is_said_never_left_a_silent_none(llm, tmp_path):
    """Mutation: drop the event from run_rollout_in_process -> red."""
    out = _run(lambda _t: "x", llm, tmp_path)
    assert out.llm_call_count is None
    (event,) = _uncounted(out)
    assert event["counted_through"] == ["httpx", "httpx2", "requests"]
    assert "no policy call" in event["detail"]
    assert "httpx2" in event["detail"]
    assert "unobserved" not in event


def test_a_model_client_on_a_client_the_sdk_cannot_see_is_named(
    llm, tmp_path, monkeypatch,
):
    """A loaded model client whose base client sends through an HTTP client
    module none of COUNTED_CLIENTS patched is named on the rollout, even
    when other calls were counted. Mutation: read only the count (or skip
    the model-client scan) -> red."""
    http3 = types.ModuleType("http3client")

    class Client:
        def send(self, request):  # pragma: no cover - never sent
            raise AssertionError

    http3.Client = Client
    base = types.ModuleType("modelclient._base_client")
    base.http3client = http3
    monkeypatch.setitem(sys.modules, "http3client", http3)
    monkeypatch.setitem(sys.modules, "modelclient._base_client", base)
    monkeypatch.setattr(policy_calls, "MODEL_CLIENTS",
                        (*policy_calls.MODEL_CLIENTS, "modelclient"))

    def agent(_text: str) -> str:
        httpx2.post(f"{llm}/chat/completions", json={})
        return "x"

    out = _run(agent, llm, tmp_path)
    assert out.llm_call_count == 1
    (event,) = _uncounted(out)
    assert event["unobserved"] == ["modelclient (http3client)"]
    assert "1 policy call(s) were counted" in event["detail"]
    assert "modelclient (http3client) sends through a client the SDK cannot observe" \
        in event["detail"]


def test_the_agents_own_count_carries_no_statement(llm, tmp_path):
    out = _run(lambda _t: RolloutOutput(final_text="x", llm_call_count=3),
               llm, tmp_path)
    assert out.llm_call_count == 3
    assert _uncounted(out) == []


def test_httpx2_is_put_back_after_the_rollout(llm, tmp_path):
    before = (httpx2.Client.send, httpx2.AsyncClient.send)
    _run(lambda _t: "x", llm, tmp_path)
    assert (httpx2.Client.send, httpx2.AsyncClient.send) == before


def test_a_client_wrapped_after_the_sdk_still_reads_as_counted(llm, tmp_path):
    """An error reporter or tracer that wraps ``send`` after the SDK (with
    ``functools.wraps``, which carries the SDK's mark over) still sends
    through the SDK's wrapper: the count is whole and nothing is named."""
    import functools

    pytest.importorskip("openai")
    original = httpx2.Client.send

    def agent(_text: str) -> str:
        inner = httpx2.Client.send  # the SDK's, inside the rollout

        @functools.wraps(inner)
        def traced(self, request, *a, **k):
            return inner(self, request, *a, **k)

        httpx2.Client.send = traced  # stays until the rollout ends
        with httpx2.Client() as c:
            c.post(f"{llm}/chat/completions", json={})
        return "x"

    try:
        out = _run(agent, llm, tmp_path)
    finally:
        httpx2.Client.send = original
    assert out.llm_call_count == 1
    assert _uncounted(out) == []
