"""A minimal agent used by the subprocess round-trip test.

Importable by design: subprocess isolation rebuilds the agent in the child, so
the entrypoint must be reachable as ``module:attr``.
"""
from __future__ import annotations

import os

from agent_flywheel import record_tool_call


class EchoAgent:
    def invoke(self, task: str) -> str:
        # A real, observed success.
        record_tool_call("lookup", {"q": task}, outcome="ok", status_code=200)
        # An application-level refusal returned as HTTP 200 -- the pair that
        # makes "read the status" wrong.
        record_tool_call(
            "charge", {"amount": 1}, outcome="failed", status_code=200,
            error="app_auth_error",
        )
        # A tool that swallowed its own exception and returned success-shaped
        # text. The honest report is unknown; the status must not survive.
        record_tool_call(
            "opaque", {}, outcome="unknown", status_code=200,
            output='{"status_code": 200, "note": "done"}',
        )
        return f"handled:{task}"


def build() -> EchoAgent:
    return EchoAgent()


class LeakProbe:
    """Reports what the child can actually see of the parent's environment."""

    def invoke(self, task: str) -> str:
        seen = sorted(k for k in os.environ if k.startswith("PERCEPTEYE_"))
        return "|".join([
            "percepteye_vars=" + ",".join(seen),
            "control_key=" + os.environ.get("PERCEPTEYE_API_KEY", "<absent>"),
            "customer_key=" + os.environ.get("JIRA_API_TOKEN", "<absent>"),
            "openai_base=" + os.environ.get("OPENAI_BASE_URL", "<absent>"),
            "openai_key=" + os.environ.get("OPENAI_API_KEY", "<absent>"),
        ])


def build_leak_probe() -> LeakProbe:
    return LeakProbe()


class Boom:
    def invoke(self, task: str) -> str:
        raise RuntimeError("agent exploded")


def build_boom() -> Boom:
    return Boom()


class Slow:
    """Blocks far longer than any timeout the test sets, so a timeout that is
    not enforced shows up as a hang rather than a pass."""

    def invoke(self, task: str) -> str:
        import time

        time.sleep(120)
        return "should never be reported"


def build_slow() -> Slow:
    return Slow()


class Medium:
    """Sleeps long enough that serving three of them sequentially is plainly
    distinguishable from serving them at once.

    Records when it ran, if told where. Concurrency is then provable by
    OVERLAP -- did all three exist at the same instant -- rather than by
    comparing a wall-clock total against a threshold, which only holds on a
    machine as fast as the one the threshold was written on.

    Not a PERCEPTEYE_ name deliberately: that namespace is stripped from the
    child environment, which is the point of `build_child_env`."""

    def invoke(self, task: str) -> str:
        import os
        import pathlib
        import time
        import uuid

        started = time.time()
        time.sleep(2.0)
        span_dir = os.environ.get("AGENT_SPAN_DIR")
        if span_dir:
            pathlib.Path(span_dir, f"{uuid.uuid4().hex}.span").write_text(
                f"{started} {time.time()}", encoding="utf-8"
            )
        return f"medium:{task}"


def build_medium() -> Medium:
    return Medium()


class NamedMethod:
    """Has BOTH a custom entrypoint and a decoy the prober would find first.

    If ``method=`` does not reach the child, the child falls back to probing,
    finds ``invoke``, and returns the decoy -- so the test fails on the value
    rather than on an exception.
    """

    def handle_task(self, task: str) -> str:
        return f"named:{task}"

    def invoke(self, task: str) -> str:
        return f"decoy:{task}"


def build_named_method() -> NamedMethod:
    return NamedMethod()


class UninstrumentedLangChainAgent:
    """An agent with NO Percepteye code in it at all.

    Not one import, not one ``record_tool_call``. If outcomes come back from
    this, they came from the adapter binding the framework's own callbacks --
    which is the entire claim of zero-instrumentation capture.
    """

    def invoke(self, task: str) -> str:
        from langchain_core.tools import tool

        @tool
        def lookup(q: str) -> str:
            """Look something up."""
            return f"found:{q}"

        @tool
        def explode(q: str) -> str:
            """Always fails."""
            raise RuntimeError("upstream refused")

        out = lookup.invoke({"q": task})
        try:
            explode.invoke({"q": task})
        except Exception:
            pass
        return str(out)


def build_uninstrumented() -> UninstrumentedLangChainAgent:
    return UninstrumentedLangChainAgent()


class ArtifactWriter:
    """Writes files where a real coding agent would: its own artifacts dir."""

    def invoke(self, task: str) -> str:
        import os
        import pathlib

        root = pathlib.Path(os.environ["PERCEPTEYE_TRAJECTORY_DIR"])
        (root / "out").mkdir(parents=True, exist_ok=True)
        (root / "result.txt").write_text(f"done: {task}\n")
        (root / "out" / "patch.diff").write_text("--- a\n+++ b\n@@ -1 +1 @@\n-x\n+y\n")
        record_tool_call("write", {"n": 2}, outcome="ok", status_code=200)
        return "wrote 2 files"


def build_artifact_writer() -> ArtifactWriter:
    return ArtifactWriter()


class TaskProbe:
    """Reports which task the SDK says this rollout was handed."""

    def invoke(self, task: str) -> str:
        from agent_flywheel import current_task_id

        return f"task_id={current_task_id()}"


def build_task_probe() -> TaskProbe:
    return TaskProbe()


class HostedProbe:
    def invoke(self, task: str) -> str:
        from agent_flywheel import hosted_model_url

        return f"hosted={hosted_model_url('openai')}"


def build_hosted_probe() -> HostedProbe:
    return HostedProbe()


class SlowAfterPolicyCalls:
    """Makes three policy calls on the rollout's own completion URL, then
    hangs past its budget -- the τ³ shape: a synchronous agent still working
    when the child's timeout fires."""

    def invoke(self, task: str) -> str:
        import time

        import httpx

        base = os.environ["OPENAI_BASE_URL"].rstrip("/") + "/"
        transport = httpx.MockTransport(lambda r: httpx.Response(200, json={}))
        with httpx.Client(transport=transport) as c:
            for _ in range(3):
                c.post(base + "chat/completions", json={})
        time.sleep(120)
        return "late"


def build_slow_after_policy_calls() -> SlowAfterPolicyCalls:
    return SlowAfterPolicyCalls()


class HangsOnTheGateway:
    """Calls the rollout's gateway and waits on an answer that never comes:
    killed at its timeout, it hangs up on the relay mid-call."""

    def invoke(self, task: str) -> str:
        import urllib.request

        req = urllib.request.Request(
            os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
            data=b"{}", method="POST", headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=600).read()
        return "should never be reported"


def build_hangs_on_the_gateway() -> HangsOnTheGateway:
    return HangsOnTheGateway()


class RecordsChecksThenHangs:
    """Records two checks as they land -- one of them twice, the later row
    standing -- then hangs past its budget: the episode the SDK cuts off,
    whose returned output never exists."""

    def __init__(self, hang_s: float = 120.0) -> None:
        self.hang_s = hang_s

    def invoke(self, task: str) -> str:
        import time

        from agent_flywheel import record_check

        record_check("db_state", "measured", value=0.0, basis="env")
        record_check("reply_sent", "measured", value=1.0)
        record_check("db_state", "measured", value=0.5, basis="env")
        time.sleep(self.hang_s)
        return "late"


def build_records_checks_then_hangs() -> RecordsChecksThenHangs:
    return RecordsChecksThenHangs()


class RecordsOnlyAnUnreadableCheck:
    """Leaves one check line that cannot be read back (a write cut short)
    and answers: the child counts it in ``checks_dropped``, once."""

    def invoke(self, task: str) -> str:
        import os
        import pathlib

        path = pathlib.Path(os.environ["PERCEPTEYE_TRAJECTORY_DIR"]) / "checks.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"id": "db_state", "status": "meas\n')
        return "ok"


def build_records_only_an_unreadable_check() -> RecordsOnlyAnUnreadableCheck:
    return RecordsOnlyAnUnreadableCheck()


class CallsThePolicyThenStops:
    """Makes two policy calls the gateway answers and one it refuses, then
    either hangs past its budget (the parent kills it) or dies without an
    answer: the child whose count would otherwise die with it."""

    def __init__(self, then: str) -> None:
        self.then = then

    def invoke(self, task: str) -> str:
        import time

        import httpx

        base = os.environ["OPENAI_BASE_URL"].rstrip("/")
        with httpx.Client() as client:
            client.post(f"{base}/chat/completions", json={})
            client.post(f"{base}/fail/chat/completions", json={})
            client.post(f"{base}/chat/completions", json={})
        if self.then == "crash":
            os._exit(3)
        time.sleep(120)
        return "late"


def build_calls_the_policy_then_hangs() -> CallsThePolicyThenStops:
    return CallsThePolicyThenStops("hang")


def build_calls_the_policy_then_crashes() -> CallsThePolicyThenStops:
    return CallsThePolicyThenStops("crash")
