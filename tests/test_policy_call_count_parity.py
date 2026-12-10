"""ONE rule for counting a rollout's policy calls, in two languages.

The control plane reconciles ``llm_call_count`` with the completions its
gateway RECORDED for the rollout, and the gateway records one only for a
call it answered successfully: a refusal is passed back as an error and
stored nowhere. So both SDKs count a call answered below 400, and a call
refused (400 or above) or never answered is not counted and does not void
the ones that were. Python used to count that way while Node withheld the
whole count when any call errored, so one agent's rollouts were held out of
training as ``llm_calls_unobserved`` under one SDK and graded under the
other.

THE SAME AT THE AGENT'S END. A call the agent started and did not wait
for was not answered when it ended: it is not counted, does not void the
calls that were, and is NAMED -- both SDKs report how many were in flight
(the ``llm_calls_in_flight`` event). Node used to withhold the whole count
for it while Python counted what was answered, so the same agent's rollout
was held out under one SDK and graded under the other.

Two tables, each run through both SDKs and compared: the predicate itself
(``policy_calls.answered`` / ``model-calls.js answered``), and real calls
against one local gateway, counted by Python's client patch and by Node's
diagnostics-channel witness feeding its counter, as ``[count, calls in
flight at the end]``. The skip rule is ``tests/node_sdk.py``'s.
"""
from __future__ import annotations

import http.server
import json
import threading
import time

import httpx
import pytest

from agent_flywheel.policy_calls import (
    IN_FLIGHT_EVENT,
    answered,
    count_policy_calls,
    in_flight_event,
)

from .node_sdk import require_node_sdk, run_node

#: Statuses as a client might hand them over.
STATUSES: list[object] = [
    100, 200, 201, 204, 299, 304, 399, 400, 401, 404, 413, 429, 499, 500, 502,
    503, 599, "200", " 200 ", "+200", "-1", "500", "2.5", 2.5, "x", "", None,
    True, False, [], {}, "1_00", "\u0663\u0660\u0660", "\u00a0200", 399.9,
    400.0, "\x1c200", "\ufeff200\u3000", "\u0085200",
]


#: Released once per ``.../slow/py/...`` request the gateway RECEIVED, so
#: Python's side knows its unawaited call is on the wire before it ends.
_SLOW_PY_ARRIVED = threading.Semaphore(0)
#: How long ``.../slow/...`` takes to answer: well past the agent's end.
_SLOW_S = 1.0


class _Gateway(http.server.BaseHTTPRequestHandler):
    """``.../status/<code>/...`` answers ``<code>``; ``.../drop/...`` hangs
    up without answering; ``.../slow/...`` answers 200 after ``_SLOW_S``;
    anything else answers 200."""

    protocol_version = "HTTP/1.1"

    def _answer(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        parts = self.path.split("/")
        if "drop" in parts:
            self.close_connection = True
            return
        if "slow" in parts:
            if "py" in parts:
                _SLOW_PY_ARRIVED.release()
            time.sleep(_SLOW_S)
        code = int(parts[parts.index("status") + 1]) if "status" in parts else 200
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    do_POST = _answer
    do_GET = _answer

    def log_message(self, *a: object) -> None:
        pass


#: name -> the calls a rollout makes, in order: ``[method, path]``, where
#: ``path`` is under the rollout's model URL unless it starts with ``^``
#: (under the gateway's root instead). A path starting with ``~`` is sent and
#: NOT waited for (``.../slow/<sdk>/...``): still in flight when the agent ends.
SCENARIOS: dict[str, list[list[str]]] = {
    "every call answered": [["POST", "/chat/completions"]] * 3,
    "one refused among answered": [
        ["POST", "/chat/completions"], ["POST", "/status/500/chat/completions"],
        ["POST", "/chat/completions"]],
    "a context-window refusal (400) among answered": [
        ["POST", "/status/400/chat/completions"], ["POST", "/chat/completions"]],
    "rate limited, then answered": [
        ["POST", "/status/429/chat/completions"], ["POST", "/chat/completions"]],
    "a call never answered among answered": [
        ["POST", "/chat/completions"], ["POST", "/drop/chat/completions"],
        ["POST", "/chat/completions"]],
    "every call refused": [
        ["POST", "/status/500/chat/completions"],
        ["POST", "/status/503/chat/completions"]],
    "no call": [],
    "a GET is not a policy call": [["GET", "/models"], ["POST", "/chat/completions"]],
    "the auxiliary route is not the policy": [
        ["POST", "/hosted/openai/chat/completions"], ["POST", "/chat/completions"]],
    "another URL is not the policy": [
        ["POST", "^/elsewhere/chat/completions"], ["POST", "/chat/completions"]],
    "a call still in flight at the agent's end among answered": [
        ["POST", "/chat/completions"], ["POST", "/status/500/chat/completions"],
        ["POST", "/chat/completions"], ["POST", "~/chat/completions"]],
    "only a call still in flight at the agent's end": [
        ["POST", "~/chat/completions"]],
}

_NODE = r"""
import { answered, createModelCallCounter } from "./src/model-calls.js";
import { createModelCallWitness } from "./src/flywheel.js";
import { endEvents, inFlightEvent } from "./src/rollout.js";
let raw = "";
for await (const chunk of process.stdin) raw += chunk;
const { statuses, gateway, scenarios } = JSON.parse(raw);
const out = { answered: statuses.map(answered), counts: {}, events: {} };
const counter = createModelCallCounter();
const witness = createModelCallWitness(() => ({
  onModelCallStarted: (event, scope) => counter.observeStarted(event, scope),
  onModelCallEnded: (event, scope) => counter.observeEnded(event, scope),
}));
const restore = witness.install();
let n = 0;
for (const [name, calls] of Object.entries(scenarios)) {
  n += 1;
  const sessionKey = `s${n}`;
  const runId = `r${n}`;
  const llm = `${gateway}/llm/v1/rollouts/rl_${n}`;
  counter.begin(sessionKey);
  const unwatch = witness.watch(llm, { sessionKey, runId });
  const pending = [];
  for (const [method, path] of calls) {
    const url = path.startsWith("^") ? `${gateway}${path.slice(1)}`
      : path.startsWith("~") ? `${llm}/slow/node${path.slice(1)}` : `${llm}${path}`;
    const sent = fetch(url, method === "POST"
      ? { method, body: "{}", headers: { "content-type": "application/json" } }
      : { method }).then((res) => res.text()).catch(() => null);
    if (path.startsWith("~")) pending.push(sent);
    else await sent;
  }
  // On the wire before the agent ends (the gateway answers it a second on).
  if (pending.length) await new Promise((r) => setTimeout(r, 200));
  const measured = counter.finish(sessionKey, { runId });
  out.counts[name] = [measured.count, measured.inFlight ?? 0];
  out.events[name] = endEvents(measured, null)?.map((e) => e.kind) ?? [];
  await Promise.all(pending);
  unwatch();
}
restore();
out.inFlightEvent = inFlightEvent(3);
process.stdout.write(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def gateway():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture(scope="module")
def node(gateway) -> dict:
    sdk, binary = require_node_sdk()
    return json.loads(run_node(sdk, binary, _NODE, stdin=json.dumps({
        "statuses": STATUSES, "gateway": gateway, "scenarios": SCENARIOS})))


def _python_count(gateway: str, n: int,
                  calls: list[list[str]]) -> list[int | None]:
    llm = f"{gateway}/llm/v1/rollouts/rl_py{n}"
    pending: list[threading.Thread] = []
    with count_policy_calls(llm) as counted, httpx.Client() as client:
        def send(method: str, url: str) -> None:
            try:
                client.request(method, url, json={} if method == "POST" else None)
            except httpx.HTTPError:
                pass  # never answered

        for method, path in calls:
            if path.startswith("~"):
                thread = threading.Thread(target=send, args=(
                    method, f"{llm}/slow/py{path[1:]}"), daemon=True)
                thread.start()
                pending.append(thread)
                assert _SLOW_PY_ARRIVED.acquire(timeout=10)
                continue
            send(method, f"{gateway}{path[1:]}" if path.startswith("^")
                 else f"{llm}{path}")
        counted.end()  # the agent ended, as the runner ends it
        result = [counted.value, counted.in_flight]
        for thread in pending:
            thread.join(timeout=10)
    return result


@pytest.mark.parametrize("i", range(len(STATUSES)))
def test_both_sdks_answer_the_same_status_the_same_way(node, i):
    assert node["answered"][i] == answered(STATUSES[i]), STATUSES[i]


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_both_sdks_count_the_same_calls(node, gateway, name):
    n = list(SCENARIOS).index(name)
    assert node["counts"][name] == _python_count(gateway, n, SCENARIOS[name]), name


def test_both_sdks_name_a_call_in_flight_at_the_end_the_same_way(node):
    """One event kind and one statement, built by each SDK's own builder;
    and the agent end that carries it, in Node, carries nothing else when
    something was counted."""
    assert node["inFlightEvent"] == in_flight_event(3)
    assert node["inFlightEvent"]["kind"] == IN_FLIGHT_EVENT == "llm_calls_in_flight"
    assert node["events"]["a call still in flight at the agent's end among answered"] == [
        IN_FLIGHT_EVENT]
    assert node["events"]["only a call still in flight at the agent's end"] == [
        "llm_calls_uncounted", IN_FLIGHT_EVENT]
    assert node["events"]["every call answered"] == []


def test_the_table_is_not_agreement_on_nothing(node):
    """Both counters answering nothing to everything would pass the table;
    these are the rule itself."""
    assert node["counts"]["every call answered"] == [3, 0]
    assert node["counts"]["one refused among answered"] == [2, 0]
    assert node["counts"]["a call never answered among answered"] == [2, 0]
    assert node["counts"]["every call refused"] == [None, 0]
    assert node["counts"]["no call"] == [None, 0]
    # Counted what was answered, voided nothing, named the open call.
    assert node["counts"][
        "a call still in flight at the agent's end among answered"] == [2, 1]
    assert node["counts"]["only a call still in flight at the agent's end"] == [None, 1]
    assert node["answered"][STATUSES.index(200)] is True
    assert node["answered"][STATUSES.index(400)] is False
    assert node["answered"][STATUSES.index(500)] is False
