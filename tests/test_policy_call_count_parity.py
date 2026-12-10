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

Two tables, each run through both SDKs and compared: the predicate itself
(``policy_calls.answered`` / ``model-calls.js answered``), and real calls
against one local gateway, counted by Python's client patch and by Node's
diagnostics-channel witness feeding its counter. The skip rule is
``tests/node_sdk.py``'s.
"""
from __future__ import annotations

import http.server
import json
import threading

import httpx
import pytest

from agent_flywheel.policy_calls import answered, count_policy_calls

from .node_sdk import require_node_sdk, run_node

#: Statuses as a client might hand them over.
STATUSES: list[object] = [
    100, 200, 201, 204, 299, 304, 399, 400, 401, 404, 413, 429, 499, 500, 502,
    503, 599, "200", " 200 ", "+200", "-1", "500", "2.5", 2.5, "x", "", None,
    True, False, [], {}, "1_00", "\u0663\u0660\u0660", "\u00a0200", 399.9,
    400.0, "\x1c200", "\ufeff200\u3000", "\u0085200",
]


class _Gateway(http.server.BaseHTTPRequestHandler):
    """``.../status/<code>/...`` answers ``<code>``; ``.../drop/...`` hangs
    up without answering; anything else answers 200."""

    protocol_version = "HTTP/1.1"

    def _answer(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        parts = self.path.split("/")
        if "drop" in parts:
            self.close_connection = True
            return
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
#: (under the gateway's root instead).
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
}

_NODE = r"""
import { answered, createModelCallCounter } from "./src/model-calls.js";
import { createModelCallWitness } from "./src/flywheel.js";
let raw = "";
for await (const chunk of process.stdin) raw += chunk;
const { statuses, gateway, scenarios } = JSON.parse(raw);
const out = { answered: statuses.map(answered), counts: {} };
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
  for (const [method, path] of calls) {
    const url = path.startsWith("^") ? `${gateway}${path.slice(1)}` : `${llm}${path}`;
    try {
      const res = await fetch(url, method === "POST"
        ? { method, body: "{}", headers: { "content-type": "application/json" } }
        : { method });
      await res.text();
    } catch { /* never answered */ }
  }
  unwatch();
  out.counts[name] = counter.finish(sessionKey, { runId }).count;
}
restore();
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


def _python_count(gateway: str, n: int, calls: list[list[str]]) -> int | None:
    llm = f"{gateway}/llm/v1/rollouts/rl_py{n}"
    with count_policy_calls(llm) as counted, httpx.Client() as client:
        for method, path in calls:
            url = f"{gateway}{path[1:]}" if path.startswith("^") else f"{llm}{path}"
            try:
                client.request(method, url, json={} if method == "POST" else None)
            except httpx.HTTPError:
                pass  # never answered
        return counted.value


@pytest.mark.parametrize("i", range(len(STATUSES)))
def test_both_sdks_answer_the_same_status_the_same_way(node, i):
    assert node["answered"][i] == answered(STATUSES[i]), STATUSES[i]


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_both_sdks_count_the_same_calls(node, gateway, name):
    n = list(SCENARIOS).index(name)
    assert node["counts"][name] == _python_count(gateway, n, SCENARIOS[name]), name


def test_the_table_is_not_agreement_on_nothing(node):
    """Both counters answering nothing to everything would pass the table;
    these are the rule itself."""
    assert node["counts"]["every call answered"] == 3
    assert node["counts"]["one refused among answered"] == 2
    assert node["counts"]["a call never answered among answered"] == 2
    assert node["counts"]["every call refused"] is None
    assert node["counts"]["no call"] is None
    assert node["answered"][STATUSES.index(200)] is True
    assert node["answered"][STATUSES.index(400)] is False
    assert node["answered"][STATUSES.index(500)] is False
