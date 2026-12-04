<div align="center">

<!-- IMAGE AND LINK URLS ARE ABSOLUTE ON PURPOSE, since the repository went
     public on 2026-10-20. This README is also every release's PyPI page
     (README.md is copied into PKG-INFO), and PyPI cannot resolve a relative
     path: it showed alt text for every figure until then. docs/assets/ is
     deliberately excluded from both the wheel and the sdist
     (tests/test_packaging.py builds the real artifacts and asserts it), so
     the figures have to be fetched from GitHub by URL.

     While the repository was PRIVATE this had to be the other way round:
     raw.githubusercontent.com is fetched anonymously and answered 404 for a
     private repository, so absolute figures broke on github.com for every
     reader, the owner included (verified 2026-09-06). If the repository ever
     goes private again, flip these back to relative paths.
     tests/test_readme_renders_on_github.py enforces the absolute form and
     that every in-repository target exists on disk. -->

# <img src="https://raw.githubusercontent.com/percepteye-ai/agent-flywheel/main/docs/assets/flywheel-spinner.gif" height="44" alt="" align="middle"> Agent Flywheel

Built and Maintained by **[PerceptEye](https://percepteye.ai)**

### **Your agent gets better at its own job. You don't run any of the training.**

Ship one line. Your agent keeps running in your process, behind your firewall, on your credentials — **unchanged** — and the model it calls keeps improving.

<!-- BADGES — `ci` is live: shields.io asks GitHub for the latest ci.yml run
     on main. While this repo was PRIVATE it rendered as a red error image,
     because shields.io queries GitHub anonymously and a private repo 404s
     (verified 2026-09-06), and from 2026-09-25 the workflow was disabled for
     cost. The repo went public and the workflow was enabled again on
     2026-10-20, so the badge is back, verbatim. Never hand-write a "passing"
     into a static badge in its place: that asserts a state nothing checks.
     `pypi` is live and asks PyPI for the published version of
     `agent-flywheel`. PyPI answers anonymous callers, so it rendered
     even while the repo was private, and it has shown the current release
     since 0.1.0 went out on 2026-09-14. This README is also each release's
     PyPI page, so it must never claim the package is unreleased.
     `ci` gets no static stand-in: the hardcoded `tests` badge below already
     carries what a reader wanted from it, and a README cannot assert its own
     pipeline state. That badge used to be hardcoded with nothing checking it,
     and it drifted: it read 695 while the suite was 749, and the Development
     section below said 695 while the docs site said 509. It is CHECKED now.
     tests/test_documented_counts_are_true.py re-derives the suite size and
     requires every published copy to match it, here and on the docs site, so
     editing one copy alone turns the suite red. Re-derive by hand with:
       .venv/bin/python -m pytest tests/ --collect-only -q -p no:warnings \
         | awk -F': ' '/^tests\/.*: [0-9]+$/{n+=$2} END{print n}'   # ->  -->
[![ci](https://img.shields.io/github/actions/workflow/status/percepteye-ai/agent-flywheel/ci.yml?branch=main&label=ci&style=for-the-badge&logo=githubactions&logoColor=white&color=22c55e)](https://github.com/percepteye-ai/agent-flywheel/actions)
[![pypi](https://img.shields.io/pypi/v/agent-flywheel?style=for-the-badge&logo=pypi&logoColor=white&label=pypi&color=3b82f6)](https://pypi.org/project/agent-flywheel/)
[![python](https://img.shields.io/badge/python-3.10%20→%203.13-3b82f6?style=for-the-badge&logo=python&logoColor=white)](https://github.com/percepteye-ai/agent-flywheel/blob/main/pyproject.toml)
<br/>
[![runtime dependencies](https://img.shields.io/badge/runtime_deps-1-f59e0b?style=for-the-badge)](https://github.com/percepteye-ai/agent-flywheel/blob/main/pyproject.toml)
[![lines changed in your agent](https://img.shields.io/badge/lines_changed_in_your_agent-0-ec4899?style=for-the-badge)](#-zero-instrumentation-concretely)
[![tests](https://img.shields.io/badge/tests-2433_·_0_skips-22c55e?style=for-the-badge)](#-development)
[![license](https://img.shields.io/badge/license-MIT-14b8a6?style=for-the-badge)](https://github.com/percepteye-ai/agent-flywheel/blob/main/LICENSE)

<br/>

[![Connect your agent at launch.percepteye.ai](https://img.shields.io/badge/connect_your_agent-launch.percepteye.ai_%E2%86%92-10b981?style=for-the-badge&labelColor=0f172a)](https://launch.percepteye.ai/onboard/agent-sdk)

<sub>Hosted control plane · free plan · no credit card · your first key in about a minute</sub>

<img src="https://raw.githubusercontent.com/percepteye-ai/agent-flywheel/main/docs/assets/flywheel-overview.gif" width="1040"
     alt="Your agent — prompt, tools and model — sits inside your infrastructure. fw.serve() wraps it from the outside with zero lines changed inside. Rollouts and observed outcomes go out; a trained policy comes back. The model row flips from your-model to a policy trained on this agent's own work, while the prompt and tools rows stay untouched.">

**[Quickstart](#-quickstart)** · [Control plane](#-the-control-plane) · [Harnesses](#-harnesses-supported) · [How the loop closes](#-how-the-loop-closes) · [Training vs production](#-two-modes-one-image) · [Production capture](#-production-observability) · [OpenTelemetry push](#-already-on-opentelemetry-push-your-spans-instead) · [Docs](https://github.com/percepteye-ai/agent-flywheel/tree/main/website/docs)

</div>

---

## <img src="https://raw.githubusercontent.com/percepteye-ai/agent-flywheel/main/docs/assets/flywheel-spinner.gif" height="26" alt="" align="middle"> A continual-learning loop around the agent you already have

Your agent already does real work. **This turns that work into training data, and delivers what it learns back as an endpoint your agent already calls.**

That is the whole product. Not a dashboard you read, not a benchmark you run — a loop that closes on its own and leaves your agent measurably better than the one you deployed.

| you get | what it actually means |
|:--|:--|
| 📈 **An agent that improves in place** | a policy trained on *this* agent's own trajectories — its prompt, its tools, its failure modes — not a generic model |
| 🤖 **Post-training you never operate** | task generation, grading, reinforcement learning, promotion gates: run by the control plane, on our GPUs |
| 🧠 **A prompt that improves too** | [prompt optimization](#-prompt-optimization-an-evolving-system-prompt) evolves the system prompt from your agent's own traces, keeps improving it as new traces arrive, and ships the approved one back beside the model |
| 🔭 **Honest evidence** | every tool call is recorded as `ok`, `failed`, or `unknown` — the third is legal, expected, and never rounded up to `ok`, so a verifier abstains instead of learning from a lie |
| 🔒 **Nothing moves** | no container, no cluster, no GPU, no inbound port; every connection is dialled out from your side |

## 🌐 The control plane

<!-- SCREENSHOTS (docs/assets/control-plane-*.png): the dashboard's own
     onboarding and agent-page components, from the dashboard's code as of
     2026-10-20 (the release that follows the one live that day), rendered
     over SAMPLE data. The agent
     "support-agent", its pefw_demo_ key and its scores are illustrative, and
     the caption says so. Re-take them when those screens change: a picture of
     a screen that no longer exists sends a new user looking for it. -->

`pip install agent-flywheel` is half of the flywheel. **The other half writes the tasks, grades every rollout and trains the model. That half is the control plane at [launch.percepteye.ai](https://launch.percepteye.ai/onboard/agent-sdk).** PerceptEye runs it on PerceptEye's GPUs, so there is nothing for you to deploy, scale or keep on call. It is also where you watch every lap, and where you approve what ships.

<p align="center">
  <a href="https://launch.percepteye.ai/onboard/agent-sdk"><img src="https://raw.githubusercontent.com/percepteye-ai/agent-flywheel/main/docs/assets/control-plane-sdk.png" width="920"
     alt="The control plane's 'Add our SDK to your agent's code' screen for an agent named support-agent: Python and Node (OpenClaw) tabs, three numbered steps (pip install, an attach() snippet, and an export of the agent's pefw_ key), and a status panel reading Agent created and Connected."></a>
  <br/><sub>Connecting an agent at launch.percepteye.ai. The screens on this page show a sample agent.</sub>
</p>

| | **the SDK** · this package | **the control plane** · launch.percepteye.ai |
|:--|:--|:--|
| **runs** | in your process, beside your agent | hosted by PerceptEye |
| **does** | runs rollouts, records every tool outcome, captures the turns you serve, picks up the approved model | writes tasks from your agent's real tools, grades every rollout, trains the policy, measures each candidate against the model you run today |
| **shows you** | one log line per lap | every agent, what it could read of each, every candidate against the champion, and the switch that moves an agent between them |
| **you bring** | `pip install agent-flywheel` | an email address |

**A key joins the two halves.** Without one, `serve()` stops before the first rollout and `attach()` keeps every turn on your own disk: nothing is sent, so nothing is trained. Both say so in one line, and the line names the page where you get a key.

<table>
  <tr>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/percepteye-ai/agent-flywheel/main/docs/assets/control-plane-signup.png" alt="The Create your account card: email, password, confirm password, and a note that a six-digit code confirms the address."><br/>
      <b>① Create a workspace.</b> An email, a password and a six-digit code. Free plan, no credit card.
    </td>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/percepteye-ai/agent-flywheel/main/docs/assets/control-plane-choose.png" alt="Choose one way to connect your agent: add our SDK to your agent's code, send the traces it already exports, connect where your traces live, or upload a trace file, with what happens next listed beside the choice."><br/>
      <b>② Connect your agent.</b> Add the SDK, or start from the traces you already export. Name the agent and get its <code>pefw_</code> key, shown once and scoped to that one agent.
    </td>
    <td width="33%" valign="top">
      <img src="https://raw.githubusercontent.com/percepteye-ai/agent-flywheel/main/docs/assets/control-plane-agent.png" alt="An agent's page: it runs the champion, with a Try the candidate button, and a candidate-versus-base table showing two improved verdicts with mean-reward and pass-rate gains."><br/>
      <b>③ Watch, then approve.</b> Every candidate is measured against the model you run today. Nothing moves until a person clicks <i>Try the candidate</i>, and moving back is the same click.
    </td>
  </tr>
</table>


### Structured replies: declare them

When your agent needs a reply it will parse as JSON -- a judge's verdict, a
tool-routing decision -- declare it on the call with `response_format`
(`{"type": "json_object"}` or `{"type": "json_schema", ...}`). Every model the
control plane routes to then hands back bare JSON, including models that would
otherwise wrap it in a markdown fence. A call that declares nothing gets the
reply exactly as the model wrote it: asking for JSON only in the prompt's
wording is not a contract the platform reads. The SDK never changes your
call's `response_format`; it records it on the turn's trace.

## ⚡ Quickstart

**1 · Get a key.** Sign up at **[launch.percepteye.ai](https://launch.percepteye.ai/onboard/agent-sdk)**, name your agent, and copy its `pefw_` key. It is shown once and scoped to that one agent.

**2 · Install it, and export the key.**

```bash
pip install agent-flywheel      # one runtime dependency: httpx
export PERCEPTEYE_API_KEY=pefw_...
export PERCEPTEYE_AGENT_MODE=training   # unset means production: serve() runs nothing
```

**Or skip the browser tab.** Once the package is installed, the terminal can get the key for you:

```bash
agent-flywheel login --agent-id my-coding-agent
```

It prints a short code and opens launch.percepteye.ai with the code filled in. Sign up or sign in, check that the code matches, and click **Approve**. The key comes back to the terminal and is stored in `~/.percepteye/credentials.json` (or `$PERCEPTEYE_HOME/credentials.json`), readable only by you, for that one agent on that one control plane. `serve()`, `attach()`, `current_policy()`, `current_prompt()` and `policy_source()` use it whenever no `api_key=` is passed and `PERCEPTEYE_API_KEY` is unset, and say so once when they first do. A stored key is consent to send, exactly as the variable is. `agent-flywheel logout --agent-id my-coding-agent` forgets it here; revoking it in Mission Control (Settings) stops it everywhere.

`serve()` offers the same thing when it starts with no key in a terminal: `No PerceptEye key found for agent 'my-coding-agent'. Create one now (free)? [Y/n]`. Answer yes and it continues with the new key. It asks only a person: in CI (`CI`, `GITHUB_ACTIONS` and the other usual CI variables), with `PERCEPTEYE_NO_PROMPT=1`, or when stdin or stderr is not a terminal, it raises the missing-key error exactly as before.

**3 · Serve.**

```python
import agent_flywheel as fw

fw.serve("my_package.agent:build", agent_id="my-coding-agent", input_shape="text")
```

> [!IMPORTANT]
> **Training takes two switches, one on each side.** `PERCEPTEYE_AGENT_MODE=training` here says this process may run practice tasks. **Allow practice runs** on the agent in Mission Control (an org admin) says the platform may send them. With only one of the two, no practice task runs: unset or `production`, `serve()` returns at once and says so; without the Mission Control permission, a training run is refused before it starts and names the permission.

**That is the integration.** You pass an importable `"module:attr"` factory so each rollout can rebuild your agent in a fresh child process. `serve()` claims rollouts, runs them, reports outcomes, and blocks until you stop it. Pass the `agent_id` you named in the dashboard: the key is bound to it.

**4 · Watch the first lap land.** The dashboard marks your agent *Connected* on its first call, and every rollout after that is graded where you can see it. Already serving users? [`attach()`](#-production-observability) records the turns you serve instead, and the dashboard shows that snippet too.

The key is the only thing your environment has to supply. The control plane's address defaults to `https://launch.percepteye.ai/api/flywheel/v1`; set `PERCEPTEYE_CONTROL_PLANE_URL`, or pass `control_plane_url=`, to point somewhere else. With no key at all, `serve()` offers to create one when a person is at the terminal, and otherwise raises before the first rollout, naming `agent-flywheel login` and the page where you get one.

Everything that can be misconfigured — entrypoint, credential, contract version, isolation mode — is checked **before the first rollout** and raises there, never mid-run.

<!-- THE KEY ROUTE, confirmed by the owner 2026-09-14 and re-pointed
     2026-10-20: PerceptEye operates the control plane, and sign-up is free and
     self-serve. Every link on this page that asks for a key goes to
     https://launch.percepteye.ai/onboard/agent-sdk, the dashboard's screen for
     connecting an agent with the SDK, which is also the SIGN_UP_URL the SDK's
     own missing-key errors print (agent_flywheel.control_plane). The Node
     README says the same; keep the two in step. -->

> [!TIP]
> Rollouts are real runs on your real credentials. Bound the first one with `max_rollouts=8` and point `artifacts_dir=` somewhere you don't mind it writing. `max_rollouts` is also the only clean exit: there is no signal handler, and Ctrl-C drains in-flight rollouts first.

### Your agent is a binary? Pass its command line.

Any CLI agent is an argv list — no protocol to implement, no change to the binary:

```python
fw.serve(["my-agent", "run"], agent_id="my-cli-agent", input_shape="text")
```

The task arrives on **stdin** and as `PERCEPTEYE_TURN_INPUT`; ordinary **stdout** is the final text. Structured JSONL is interpreted only when you pass an explicit `command_output_adapter`, so core never guesses a customer's event vocabulary. Mark an argv position with `fw.TASK` if your CLI takes the task as an argument.

## 🧩 Harnesses supported

| harness | surface | integration |
|:--|:--|:--|
| **LangChain** · **LangGraph** · **Google ADK** | 🐍 Python | adapter auto-binds — **zero code in your agent** |
| **any CLI agent** | ⌘ CLI | `fw.serve(["my-agent", "run"], ...)` — nothing added to the binary |
| **any structured CLI** | ⌘ CLI | provide a `CommandOutputAdapter`; the generic `StreamFormat` parser can reconcile tool lifecycles |
| **prime-agent** *(optional example)* | ⌘ CLI | argv + explicit `PrimeAgentOutputAdapter` — **[worked example →](https://github.com/percepteye-ai/agent-flywheel/tree/main/examples/prime_agent)** |

Adapters are on by default (`adapters="auto"`) and bind every built-in whose framework is installed. No adapter imports its framework until you bind it, so they add **zero dependencies**. Shipping your own is one entry-point factory in the `agent_flywheel.adapters` group.

The command adapter is explicit and optional. Capture from it survives clean exits, non-zero exits and timeout kills — a rollout that died is exactly the one you need the tool calls from. With no adapter, structured stdout remains ordinary stdout and makes no telemetry or model-call-count claim.

*Agent written in JavaScript or TypeScript* (the Vercel AI SDK, LangChain.js, LangGraph.js, Mastra, the OpenAI SDK), *or running in OpenClaw or DeepSeek Harness?* That is the Node SDK, `npm install @percepteye/agent-flywheel` → [`percepteye-ai/agent-flywheel-node`](https://github.com/percepteye-ai/agent-flywheel-node).

## 🔁 How the loop closes

<p align="center">
  <img src="https://raw.githubusercontent.com/percepteye-ai/agent-flywheel/main/docs/assets/flywheel-loop.gif" width="980"
       alt="The SDK integrating into a customer's agent and talking to the control plane. On the left, inside your infrastructure: pip install, the harness, your agent unchanged, and its trajectory. A dashed trust boundary runs down the middle. On the right, the control plane generates tasks from your tool surface, scores every rollout, trains the policy, and hands a candidate back as an endpoint you can call.">
</p>

**Register once, then loop forever.** Every lane crosses the trust boundary **outbound, opened from your side**.

| beat | what happens | who does the work |
|:--|:--|:--|
| **⓪ Onboard** | the SDK describes your agent from inside its own process and registers it — once, before the first rollout | automatic; `introspect=False` opts out |
| **① Claim** | your process long-polls for a rollout; leases heartbeat, and held results are delivered before more work is claimed | you dial out |
| **② Run** | fresh child process, own environment, single-use credential, own trajectory | your agent, unchanged |
| **③ Record** | every tool call lands as `ok` / `failed` / `unknown`; artifacts collected on every path | adapters, from the outside |
| **④ Score & train** | tasks generated from your real tool surface, graded against compiled checks, then trained | **PerceptEye — you build none of it** |
| **⑤ Improve** | your production agent picks up the promoted policy; the next lap runs on the better agent | one call at startup |

That last beat is what makes it a flywheel rather than a pipeline: **the better agent generates the better evidence.**

### 🧷 An outcome is never silently lost

A rollout that ran must leave a record, or say why it could not. Both halves of
that are mechanisms, not intentions:

- **Spooled before the first send.** The outcome is written to a durable outbox
  under your `artifacts_dir` *before* the result is POSTed, so a process killed
  mid-request still delivers. The next process over the same directory drains
  it, and **that drain runs before the next claim** — so a held result can
  never be starved by new work. A result the control plane could not take (it
  was restarting, say) is also resent **in the background within seconds**,
  backing off to 30s at most, whether or not a slot is free — so it lands
  while whoever is waiting for it is still waiting.
- **A permanent refusal is retired, never deleted.** If the control plane
  refuses in a way redelivery cannot fix, the reason is written into the record
  and the file is renamed out of the retry set — it is not unlinked, and the
  rollout's trajectory is kept beside it. You are told, in one line, where both
  are. Retired names are uniquified, so a second refusal of the same rollout
  cannot overwrite the first.
- **Your agent's turn is bounded well inside the episode.** `serve()` derives a
  per-call ceiling from the episode budget and leaves a delivery reserve, so a
  provider that accepts a connection and never answers costs you one timeout
  instead of the whole episode. Adapters translate that ceiling into whatever
  their harness understands; the arithmetic lives in one place.
- **`serve()` writes no bearer credential where your agent runs.** The outbox
  sits inside the directory your agent runs in, so it never holds a lease
  token. Each rollout's lease is written down only under `$PERCEPTEYE_HOME`
  (`leases/<agent>/`, beside the `credentials.json` that `login` writes): 0600,
  in 0700 directories, removed the moment the rollout settles. It is there so
  that a process that dies mid-rollout does not strand its work: **the next
  start hands back every rollout a process that is gone was still running**,
  before it claims anything, and the control plane requeues them at once
  instead of when their leases lapse. (The goose hook, which has no long-lived
  process to hold it, keeps the lease of the one rollout it claimed the same
  way, in a `claim.json`, until it reports.)

The reason this is spelled out: a delivery path that fails silently is
indistinguishable from an idle queue. `on_event` is how you tell them apart —
`claim_empty` is an empty queue, `claim_failed` is a broken route, and
`outcome_spooled` / `outcome_undeliverable` name a result that is being held or
has been retired.

Beat ⓪ is why you never write a task list. Tasks come from **the tool surface you actually have** — read after templating and conditional registration, so it is the prompt your agent really assembled, the tools it really registered, the sub-agents it really built. A CLI agent with no object to read is warmed up once, well under a second, and described from that.

## 🎚 Two modes, one image

One variable decides whether a deployment does training work. The same container does either, with no code edit.

```bash
PERCEPTEYE_AGENT_MODE=training
PERCEPTEYE_AGENT_MODE=production    # the default when unset
```

**Training is always an explicit choice.** A training process runs tasks we write through your agent's real tools, so point it at a test or sandbox backend, never the one your users depend on. Nothing about it happens by default: a deployment that never set the variable is a production deployment. Mission Control has the second switch, **Allow practice runs** on the agent, and both must be on.

| | `training` | `production` |
|:--|:--|:--|
| **pick it for** | a machine you're happy to lend to rollouts | the deployment serving your users |
| `fw.serve(...)` | claims and runs rollouts | returns `0` immediately, **before opening any connection** |
| needs a key (the URL has a default) | yes | no |

An unrecognised value **raises** rather than guessing: a typo that silently picked `training` would keep spending your credentials with nothing printed. (`train`, `rollout`, `fine-tuning` also mean contribute; `prod` and `serving` mean don't. `mode=` in code beats the variable, and the printed line says when that happened.)

> [!IMPORTANT]
> The switch gates **`serve()`** — the call that does training work. It does not gate `attach()` — that *is* the production surface. Gating both would mean the correct setting for a production agent was `training`.

**Contribute nothing, still get the trained model.** No `serve()`, no `attach()`, no registration:

```python
kw = fw.apply_current_policy(agent_id="my-agent")
if kw:                                   # {} means keep your current config
    client = OpenAI(base_url=kw["base_url"], api_key=kw["api_key"])
    model = kw["model"]

served = fw.current_prompt(agent_id="my-agent")          # the approved prompt
decision = fw.prompt_decision(served)                   # may I apply it?
if decision.apply:
    system_prompt = decision.text
else:
    log.info("keeping the current prompt: %s", decision.reason)

src = fw.policy_source(agent_id="my-agent", on_change=reconfigure)
snap = src.current()                     # per turn; between refreshes it's a cache read
# Fall back to your OWN prompt, not the last one applied: a withdrawn or
# refused prompt must stop running.
system_prompt = snap.prompt.text if snap.prompt.apply else MY_PROMPT
```

**The prompt keeps improving after you approve it.** Mission Control goes on evolving the system prompt from the traces your agent keeps producing, including while a person has not yet decided the last improvement. Each round has to beat the candidate already waiting, so whatever is approved next is the best prompt found so far, and the older waiting one is retired from your queue. `snap.prompt` is `prompt_decision()`'s answer for the approved prompt served *now*. The SDK re-reads the text only when `/policy/current`'s `prompt_generation` names a different approval, so the poll never carries your prompt. Read it per turn, like the model: a turn never changes prompt halfway, and the next turn runs the newest approval. An empty or failed read never takes an applied prompt away.

**Nothing polls in the background.** The refresh runs inside your call — no timer, no poller — so a promotion *or a rollback* reaches production with no redeploy. After its first success `policy_source()` keeps serving the last good policy, so a network blip can never silently demote production back to the untrained model.

`prompt_decision()` is the whole rule in one call, and the SDK never applies a prompt for you: it checks that a prompt is actually being served, that your own baseline prompt has not changed since the pair was certified, that the bundle's status is one a person approved, and that the prompt's identity matches the checkpoint it was certified against. `apply` is false unless all four hold, `reason` says which one failed, and `text` is `None` rather than `""` — so a refusal can never blank the instructions your agent is already running on. The Node SDK asks the identical question, and [`tests/test_prompt_decision_parity.py`](https://github.com/percepteye-ai/agent-flywheel/blob/main/tests/test_prompt_decision_parity.py) drives one table of cases through both implementations and asserts every field of the answer agrees.

## 🧬 Prompt optimization: an evolving system prompt

The model is not the only thing that improves. Mission Control also **evolves your agent's system prompt** from the traces it records, and you can use it without training a model at all.

- **Evolutionary, not one-shot.** Each generation proposes candidate edits to your prompt as diffs against your own baseline (never a rewrite from nothing), grounded in where your agent actually failed. It scores every candidate on several separate axes, keeps the Pareto frontier rather than blending them into one number, and feeds what the frontier got wrong into the next generation's edits. A candidate whose diff does not apply cleanly is rejected, never run.
- **Learned from your agent's own decisions.** For an agent connected through this SDK, a prompt run replays its recorded decisions, so it needs the model-content tier (see [Production observability](#-production-observability)): the traces must hold what the model saw. Nothing is re-run against your users.
- **It keeps improving while you decide.** Your agent keeps producing traces after a round finishes, so optimization keeps running, including while a person has not yet decided the last improvement. Each new round starts with the candidate already waiting as the bar to beat. It is replaced only by a prompt that measures better, and the older waiting prompt is retired from your queue, so the one in front of the approver is always the best found so far. An approval already granted is never taken back.
- **Certified, then approved.** The winning prompt is certified in a full-scale run, paired with the checkpoint it was measured on, and goes to your Decisions queue as one bundle. Nothing reaches your agent until a person approves it ([below](#-nothing-reaches-your-users-until-a-person-approves-it)).
- **Applied by you, per turn.** `current_prompt()` / `prompt_decision()` or `policy_source()` ([above](#-two-modes-one-image)) pick up each new approval without a restart. The bytes served are pinned at approval: a later round can never change what an approval already covers.

Is it ready for my agent? `training_eligibility(agent_id=...)["prompt_optimization"]` says which path a run takes (`mode`), whether it `can_run`, and if not, what it `needs`, in a sentence you can show a person. `list_runs(include_prompt_evolutions=True)` lists the prompt runs beside training runs ([Runs, eligibility and evaluation sets](#-runs-eligibility-and-evaluation-sets)).

### How a new prompt reaches a running agent

Nothing is pushed into your agent. Your process pulls, and **your code makes the swap**:

1. Once per turn, `policy_source().current()` returns a cached snapshot. When `ttl_s` runs out, that same call re-reads `GET /policy/current` inside your call. There is no background thread.
2. The policy carries `prompt_generation`, which names the approval being served. Only when it differs from what you hold does the SDK fetch the text from `GET /prompt/current`. Unchanged, the poll never carries your prompt.
3. `snap.prompt` is `prompt_decision()`'s answer for that text. You apply `snap.prompt.text` at the start of a turn when `snap.prompt.apply` is true, and your own prompt otherwise. A turn never changes prompt halfway, and the next turn runs the new approval.
4. An empty answer or a failed read changes nothing: the snapshot keeps the prompt it held. A withdrawal is the one answer that takes it away (`apply` false, `reason` saying a person withdrew it), so the next turn runs your own prompt.

The delay is roughly one `ttl_s` plus one turn after the approval, with no redeploy and no restart. Without `policy_source()`, `current_prompt()` + `prompt_decision()` is the same check, done whenever you call it.

### Tool descriptions, approved with the prompt

An approved prompt may also carry rewritten descriptions for your agent's tools. `/prompt/current` serves them as `tool_descriptions` beside the text, and `prompt_decision()` hands them out as `decision.tool_descriptions` only when the decision applies; an absent or malformed overlay is none, and your own descriptions stand. Scope a turn with the decision and the adapters apply them: `with px.turn(prompt=snap.prompt):` makes the ADK adapter send the approved descriptions, and for LangChain, whose callbacks cannot change a request, `model.bind_tools(fw.apply_tool_descriptions(tools))` inside the turn binds copies (your tools are never edited).

### Turn feedback and full traces feed it

The optimizer learns from the whole trace and from what your users did with each turn. `px.report_turn_feedback("corrected", turn_id=tid)` uploads that signal for a production turn (`tid` is what `turn()` yielded). For an agent that calls a provider directly, one line records every model call of a turn under the model-content tier, observing only:

```python
from openai import OpenAI
client = fw.wrap_openai(OpenAI())     # also wrap_anthropic, wrap_gemini
```

### Approving a new prompt

Each winning prompt arrives as one **prompt-pair delivery**: the prompt, the checkpoint it was certified with, and its 2×2 evaluation (base or tuned model × your prompt or the new one). It waits for a person with write access to your organization.

**Approve it in Mission Control → Decisions.** That is the whole step: approving the decision makes the prompt servable, and from that moment `/prompt/current` serves it and running agents pick it up as described above. Only the explicit approve and reject controls can resolve it: a language model reading "sure, go ahead" is recorded as *answered*, which does not approve. If the prompt can no longer be served exactly as it was approved, the decision records why, and nothing is served.

The same step over the API, with a customer-automation key (`mck_`):

```bash
curl -X POST "$MC/api/v2/approvals/$APPROVAL_ID/approve" -H "Authorization: Bearer $MCK" -H "Content-Type: application/json" -d '{}'
```

The answer's `context.completion` says what happened: `confirmed`, or `refused` with the reason. `GET /api/v2/prompt-deliveries` lists deliveries with their `status`: `pending_approval`, `approved`, `delivered`, `superseded` (with `superseded_by` naming the newer one that replaced it before it was decided), or `withdrawn`.

**What runs on its own, and what never does.** Starting optimization rounds, certifying the winner and assembling the delivery are automatic by default, and `GET /api/v2/autonomy/flags` shows each one's current setting. **Approval is never automatic.** No setting serves a prompt a person did not approve, so "auto" means the next candidate is always ready and waiting, not that it ships itself.

### Withdrawing a prompt, and other ways to stop

- **Withdraw** an approved prompt in Mission Control → **Prompts** → the prompt → *Versions of this prompt* → **Withdraw**. It stops being served at once. The prompt approved before it serves again, or, if none is left, running agents are told it was withdrawn and go back to their own prompt within one refresh, with no restart. Over the API:

  ```bash
  curl -X POST "$MC/api/v2/prompt-deliveries/$DELIVERY_ID/withdraw" -H "Authorization: Bearer $MCK" \
       -H "Content-Type: application/json" -d '{"reason": "answers got too long"}'
  ```

  A withdrawn prompt cannot be approved back into service; approve a newer delivery instead.
- **Reject** a waiting delivery in Decisions, and nothing changes for your agent.
- **Stop applying** on your side at any time: don't apply `snap.prompt`, and the prompt in your code stands.

## ✋ Nothing reaches your users until a person approves it

**Both halves of an improvement — the model and the prompt — require a human decision.** Not a threshold, not a scheduler, not a language model reading a report and deciding it looks good.

**The model.** Your agent keeps serving the model it is on today — the **champion** — until *all three* of these are true, and every one of them fails closed back to it:

1. **A person with the operator role moves that agent onto the candidate**, from the dashboard. It is an explicit, role-gated call on that one agent. No promotion applies it, no percentage rollout applies it, and there is no automatic path to it — moving *back* is the same call with the other value, which is what makes rollback fast enough to use during an incident.
2. **The candidate's certification did not go against it.** A verdict of *regressed*, *inconclusive* or *escalated* makes it unservable — the same set the promotion gate itself refuses on, so a candidate your agent could be moved onto is one that gate would also have accepted.
3. **It is genuinely deployed somewhere your agent can call.** An address that is a stored artifact rather than a running endpoint — a bucket or file path — is refused, so an approved candidate that nobody has served yet keeps the champion in place instead of pointing your agent at something that answers nothing. **The SDK re-checks this itself** rather than trusting the answer: `endpoint_kwargs()` — the one place a served policy becomes client arguments, and what both `apply_current_policy()` and `policy_source()` go through — returns `{}` and logs why, on the same prefix set the Node SDK refuses on. [`tests/test_served_model_is_servable.py`](https://github.com/percepteye-ai/agent-flywheel/blob/main/tests/test_served_model_is_servable.py) drives both implementations and asserts the two agree.

**The prompt** is a separate chain with its own approval: the control plane serves a prompt only from a delivery a person approved, and `prompt_decision()` above re-checks that status on your side before anything is applied.

**And no language model can grant either approval.** Promoting a model, delivering a prompt pair, and promoting a research result are all marked irreversible in the approval system: only the explicit approve or reject control can resolve them. A model reading free-form text and interpreting "sure, go ahead" as consent is recorded as *answered* and never as *approved*, so it cannot promote, deliver, or roll anything out.

## 🔭 Production observability

`attach()` records the turns you are **already serving** — same adapters, same tri-state outcomes, same trajectory format as a rollout.

```python
px = fw.attach(agent_id="support-agent", trajectory_root="/var/lib/percepteye")

with px.turn(task_id=case_id, conversation_id=conv_id,
             input_text=user_text) as turn_id:
    reply = agent.invoke(user_text)      # your agent, unmodified

px.record_answer(turn_id, reply)         # after the scope closes — the answer exists now
```

**It captures. It never reroutes.** Adapters bind with no endpoint at all, so attaching cannot re-point a single byte of production traffic. Everything fails open: an unreachable control plane costs you the observation and nothing else.

For identity-bound production analysis, pass the same live Python agent as
`execution_entrypoint=` together with adapter-authored
`attested_execution_components`. The SDK emits
`agent_fingerprint.execution_sha256` only when its prompt/tools/model/sub-agent
discovery is exact and the opaque component evidence is valid; otherwise the
field stays absent. It is persisted per turn and projected to OTel as
`percepteye.agent.execution_sha256`. `attach()` does not claim a policy identity:
the policy it reads is informational and does not prove what your application ran.

`task_id=` is optional, opaque correlation evidence for your own case, job, or
work item. The SDK persists it, includes it in the turn upload, and projects it
as `percepteye.task.id`; it does not interpret the value or generate advice.
Supplying it grants no training eligibility. Control-plane clustering and
dataset services validate any later trace-to-task binding.

> [!IMPORTANT]
> **Upload is opt-in per agent and off by default.** A production turn is your end user's message and the answer you gave them, so nothing is sent until an operator enables capture for that agent. Until then turns accumulate as trajectory directories under the `trajectory_root` you named and go nowhere.
>
> **No restart needed to enable it.** While the answer is no, the SDK re-reads the verdict on its flush cadence and starts uploading as soon as an operator says yes. `px.may_upload` is the live answer; `px.upload_refusal` is the sentence explaining a `False`.

`input_text=` and `record_answer()` are the two lines that carry the turn's text, and both are yours to pass — they are your end user's message and the answer your code returned, which no adapter can tell apart from the rest of a model call. Once capture is on, uploading is automatic: answered turns go every 32 turns on a short-lived daemon thread, and an `atexit` hook sends the rest. Uploads never raise into your process and never block a turn on the network.

**Then tell it how the turn turned out.** The turn id `turn()` yields is the join key for what happens afterwards — the case was resolved, a person had to take over, the customer came back:

```python
px.report_outcome("resolved", turn_id=turn_id)                 # this turn settled it
px.report_outcome("reopened", conversation_id=conv_id,         # ...or the whole conversation,
                  value=129.50, note="refund re-requested")    # with a number and a short note of your own
```

The outcome is one of `resolved`, `escalated`, `reopened`, `abandoned`, `thumbs_up`, `thumbs_down`; anything else raises `agent_flywheel.InvalidOutcome` where you wrote it. Name the `turn_id`, the `conversation_id`, or both, and report as many as happen — resolved today and reopened next week are two outcomes, and neither replaces the other. `value=` is an optional number, `note=` an optional remark of at most 1,000 characters (the control plane masks personal data in it before storing it), `occurred_at=` defaults to now, and `outcome_id=` is the idempotency key if you want your own. It follows the turn in every way that matters: **it is a no-op once the control plane says capture is not enabled for the agent** (it returns `None` and keeps nothing; reported before that answer is known, it is kept — at most 1,000 of them, oldest dropped first, with a warning saying the control plane has not answered — and the upload asks again), and once enabled it is queued on disk under `trajectory_root`, sent off your thread, retried until the control plane acknowledges it (for up to a week, across restarts) — except a record the control plane refuses by name, which is dropped with a warning while the rest of its batch is sent — and never raises for anything but a value the vocabulary does not have. An outcome is your report of what happened next — a weak label the platform keeps beside the turn, not a grade, and nothing is trained on it directly.

**An episode the platform ran has outcomes too.** When your agent is served a training episode, the request carries the episode's id (`agent_flywheel.current_rollout_id()`), and it joins what happened afterwards to that episode the way `turn_id` joins a production turn:

```python
px.report_outcome("resolved", episode_id=episode_id)           # how the whole episode turned out
px.report_turn_feedback("corrected", episode_id=episode_id,    # ...and what the user did with
                        turn_index=3)                          # one turn of it (0 is the first)
```

`episode_id=` is one more thing an outcome can name, alone or beside a `turn_id` or `conversation_id`. `report_turn_feedback` takes one word from a closed vocabulary — `accepted`, `corrected`, `repeated`, `escalated`, `abandoned` (`agent_flywheel.TURN_FEEDBACK_SIGNALS`) — and anything else raises `agent_flywheel.InvalidFeedback` naming the five. It returns the feedback's id (`feedback_id=` is the idempotency key if you want your own) and is queued, sent off your thread and retried exactly as an outcome is. Neither is your end users' production traffic, so **neither waits for production capture to be enabled**: an outcome naming only an episode, and all feedback, are sent as soon as the agent is attached. Both are weak labels — kept beside the episode's evidence as readings, never a grade. No answer of the control plane reaches your code. Per-turn feedback follows the outcomes' rules: a report the control plane refuses — in a 4xx, or by name inside a 200 (`accepted: false`) — is dropped alone, named in one warning with the control plane's own word, and the rest of its batch is sent; a 403 (a key without the scope) stops sending for that process and keeps what is waiting on disk; a 401 or 410 keeps it for a later flush. Only a control plane with no feedback route at all (a 404 or 405: it predates it) has what was waiting dropped, said once, and no more sent by that process. A control plane whose episode intake is switched off answers 503 with a Retry-After: the request is retried as the header says, and what is waiting stays for a later flush. An id or a note holding a lone surrogate is refused where you wrote it, as the control plane would refuse it.

**Feedback on a production turn is uploaded and rides its trace.** A production turn has no episode, so `px.report_turn_feedback("corrected", turn_id=turn_id)` names it by the id `turn()` yielded instead. It is queued and uploaded like an episode's (`POST /turn-feedback` takes a production turn by its `turn_id`), and it also goes where an OTLP-exported turn went: your TracerProvider (with the `otel` extra). The turn's span has ended by the time its user acts, and an ended span takes no event, so the SDK records a span of its own, `percepteye.turn.feedback`, LINKED to the turn's spans (OpenTelemetry's relation between causally related spans that are not parent and child) and carrying the turn's `percepteye.turn.id`, with one event: `percepteye.turn.feedback` at `occurred_at`, attributes `percepteye.turn.feedback.signal` and `percepteye.turn.feedback.id`. It starts a trace of its own. An OTLP export of your traces to the control plane delivers it with the turn. It returns the feedback's id once it is queued or that span is recorded, and `None` when neither happened. Name a turn one way: `turn_id`, or `episode_id` and `turn_index`.

> [!IMPORTANT]
> **What your model saw is a second, separate opt-in, also off by default.** With the model-content tier granted for the agent, the LangChain and Google ADK adapters also *observe* each model call inside a turn — the system prompt, the whole conversation history, the tool definitions and every tool result — and the turn uploads it as one [OpenTelemetry GenAI](https://opentelemetry.io/docs/specs/semconv/gen-ai/) trace (`genai_trace`). Observation only: no call, response or tool result is changed, nothing is truncated, and a turn whose model boundary was not observed carries no trace rather than one rebuilt from its text. Without the grant none of it is recorded, not even locally. The control plane grants the tier only while exactly one active Product declares the agent, because a trace is kept only for a turn it can attribute to a Product; if the agent becomes shared, recording stops when the control plane refuses a trace for that reason, and resumes once the grant is back. `px.may_capture_model_content` is the live answer; `px.model_content_refusal` is the sentence explaining a `False`. Prime Agent is served as a `serve()` command, and its JSON stream carries neither its system prompt nor its tool definitions, so no model content is captured for it.

Production turns are **graded advisory, always** — they were produced by whatever you run, so they inform training rather than being scored as rollouts are. Training capacity still comes from `serve()`.

**Your Product's workflow rules** travel with `rules=[...]` on `attach()` or `serve()` — prose rules such as *"ask for the widget colour before placing any order"*, declared once after the registration and filed under the one Product that declares the agent, as training guidance for the decisions they apply to. Nothing your agent is served changes. `None` sends nothing, `[]` retracts, the last writer wins, and a refusal never stops the agent: `px.rulebook_refusal` says why, in the control plane's own words. See *A Product's workflow rules* in [the configuration docs](https://github.com/percepteye-ai/agent-flywheel/blob/main/website/docs/configuration.md).

## 📤 Already on OpenTelemetry? Push your spans instead

If your agent already records its model calls as OpenTelemetry spans — the [GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/), with message content — you can point its OTLP exporter, or your OpenTelemetry Collector, at the control plane instead of installing this SDK. The control plane learns from the conversations those spans record as they arrive, exactly as it does from the turns this SDK uploads, and each improvement of your agent starts from them.

**When to push instead of using the SDK.** Push when the agent is already instrumented with OpenTelemetry, or runs where this SDK cannot be installed, and what you want is for its production traffic to drive the improvement loop. Use the SDK when you also want rollouts — practice tasks written for your agent, which it works through and which are graded — because spans only carry what your agent already did. Send each conversation one way only: pushed spans and uploaded turns are both kept, so the same traffic sent both ways is learned from twice.

**The endpoint** is per agent, under your control plane's URL (the `PERCEPTEYE_CONTROL_PLANE_URL` the dashboard shows when you add the agent):

```
POST $PERCEPTEYE_CONTROL_PLANE_URL/agents/<agent_id>/otlp/v1/traces
```

In the dashboard, add the agent with **New mission → An agent → It sends OpenTelemetry**: one click names it, gives it its key and registers it, then its **Permissions** step opens, then its full endpoint is shown, ready to copy (and again on the agent's own page, its **Agent** tab). With the OpenTelemetry SDK's exporter:

```bash
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="$PERCEPTEYE_CONTROL_PLANE_URL/agents/support-agent/otlp/v1/traces"
export OTEL_EXPORTER_OTLP_TRACES_HEADERS="Authorization=Bearer%20$PERCEPTEYE_API_KEY"
export OTEL_EXPORTER_OTLP_TRACES_PROTOCOL=http/protobuf
```

`%20` is the space: OpenTelemetry reads these headers URL-encoded. If the process exports only traces, `OTEL_EXPORTER_OTLP_ENDPOINT` set to the same URL without `/v1/traces` works too; the exporter appends it. From a Collector, add an exporter to the traces pipeline you already run:

```yaml
exporters:
  otlphttp/percepteye:
    traces_endpoint: ${env:PERCEPTEYE_CONTROL_PLANE_URL}/agents/support-agent/otlp/v1/traces
    headers:
      Authorization: "Bearer ${env:PERCEPTEYE_API_KEY}"
service:
  pipelines:
    traces:
      exporters: [otlphttp/percepteye]
```

**Auth** is the agent's own key (`pefw_…`), sent as a Bearer token: the key you get when you add the agent in the dashboard (**New mission → An agent**). A key bound to a different agent is refused.

**Consent comes first, and nothing is read without it.** The agent has to be known to the control plane, and both capture switches have to be on in the **Permissions** step of adding it: its conversations, and their message text. Until both are on, every push is answered `403` and nothing in it is read. The model-content tier is granted only while exactly one active Product declares the agent, as for the SDK. The dashboard's **It sends OpenTelemetry** path registers the agent for you; the push endpoint never registers an agent itself. Through the API instead, an agent that never runs this SDK registers once, so that its Permissions can be switched on:

```bash
curl -X POST "$PERCEPTEYE_CONTROL_PLANE_URL/agents" \
  -H "Authorization: Bearer $PERCEPTEYE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"agent_id": "support-agent", "mode": "production", "discovered_agent": null}'
```

`"discovered_agent": null` records that the agent describes nothing about itself, as a production process does, rather than that you switched that description off.

**What the endpoint takes and answers**, per the OTLP/HTTP specification:

- an `ExportTraceServiceRequest` as `application/x-protobuf` or `application/json`, optionally with `Content-Encoding: gzip`;
- `200` with an `ExportTraceServiceResponse` in the same content type, whose `partial_success` counts the spans not kept and says why;
- `429` when your organization's share of the endpoint is busy or over its rate, and `503` when the control plane is, each with `Retry-After`; the OpenTelemetry exporters and the Collector retry these on their own;
- `400`, `403` and `415` for a request it will never take: retrying it does not help.

There is no size cap. Each request is spooled to disk and read in bounded memory, and one this host's disk cannot hold is answered `507` with a `google.rpc.Status` before it is read. Batches, as the OpenTelemetry SDK's batch processor and the Collector send by default, are learned from soonest.

**Personal data is kept, and never learned from.** The message content of every span is scanned for personal data. A request whose spans hold any is kept, recorded and excluded from training, and the response's `partial_success` message says so (with no span rejected). Spans that carry this SDK's own rollout marker (`percepteye.rollout.id`) are not kept, and are counted as rejected: rollouts reach the control plane through the SDK.

**Seeing it arrive.** The agent's **Agent** tab in the dashboard counts the spans it has pushed, beside the turns the SDK uploaded, and how many of each are kept but not learned from, and why.

## 🧪 Zero instrumentation, concretely

This LangChain agent contains no reference to Agent Flywheel of any kind:

```python
# lc_agent.py — your existing agent, untouched
from langchain_core.tools import tool

@tool
def lookup(q: str) -> str:
    """Look something up."""
    return f"found: {q}"

class Agent:
    tools = [lookup]
    def invoke(self, task: str) -> str:
        return str(lookup.invoke({"q": task}))

def build():
    return Agent()
```

Served with the two-line `fw.serve()` integration from the [Quickstart](#-quickstart), the rollout reports:

```json
"tool_calls": [{"name": "lookup", "arguments": {"q": "count to three"},
                "outcome": "unknown", "status_code": null,
                "output": "found: count to three", "latency_ms": 0.199}]
```

**Not one `agent_flywheel` import produced that record**, and it is enforced by [`tests/test_zero_instrumentation.py`](https://github.com/percepteye-ai/agent-flywheel/blob/main/tests/test_zero_instrumentation.py). One `record_tool_call` where you *do* know the answer gets you the rest:

```python
from agent_flywheel import record_tool_call

record_tool_call("charge_card", {"amount": 4200}, outcome="ok", status_code=201)
```

## 📋 Runs, eligibility and evaluation sets

`agent_flywheel.customer_api` reads the customer-automation API (customer contract 1.58.0; every read works against a server from 1.30.0 on) on the same origin as the control plane, under `/api/v2`. It needs a customer-automation key (`mck_`, from `pe login` or the dashboard's Settings), passed as `api_key=` or set as `PERCEPTEYE_MC_API_KEY`. An agent key (`pefw_`) is refused before anything is sent.

```python
from agent_flywheel.customer_api import CustomerApiClient, CustomerRefusal

with CustomerApiClient() as mc:
    runs = mc.list_runs(product_id="prod_123", include_prompt_evolutions=True)
    path = mc.training_eligibility(agent_id="agent_123")["prompt_optimization"]
    on_gpus = mc.training_eligibility(training_location="platform_gpu")["training_locations"]
    sets = mc.list_eval_sets(product_id="prod_123", limit=20)
    security = mc.hillclimb_security("run_123")["measurement"]["state"]
```

A refused request raises `CustomerRefusal` with the body's `code`, `message`, `customer_message`, `customer_words`, `remediation`, `fault_owner`, `retryable` and `detail` (the refusal's own evidence, such as a diverged train's `learning_rate`). `plain_words` is what to show a person. The codes this SDK knows are exported in groups (`RUN_LIST_`, `PROMPT_RUN_`, `ATTACK_`, `CYBER_`, `TRAINING_` and `AGENT_REFUSAL_CODES`). `training_location=` (`platform_pool` or `platform_gpu`) needs Mission Control 1.50.0: an older server ignores it and answers for the organization's own setting, so that answer raises `CustomerContractTooOld` instead of being returned. The Node SDK has the same client in `@percepteye/agent-flywheel/customer-api`.

## ⚙️ Configuration

| variable | meaning |
|:--|:--|
| `PERCEPTEYE_CONTROL_PLANE_URL` | control-plane base URL; unset, it defaults to `https://launch.percepteye.ai/api/flywheel/v1` |
| `PERCEPTEYE_API_KEY` | your flywheel key, from [launch.percepteye.ai](https://launch.percepteye.ai/onboard/agent-sdk) |
| `PERCEPTEYE_AGENT_MODE` | `production` (default) or `training` — [one switch, both ways](#-two-modes-one-image) |
| `PERCEPTEYE_INTROSPECT` | `0` disables agent discovery |
| `PERCEPTEYE_TRAJECTORY_DIR` | one explicit trajectory directory, for a single run |

Two of them change behaviour; the rest are an address, a credential and a location, and the first two are overridable in code as `control_plane_url=` and `api_key=`. `serve()` also takes `isolation` (`"subprocess"` is the default and the only mode with a real timeout), `concurrency`, `method`, `rollout_timeout_s`, `execution_snapshot` (a generic adapter-owned prepare/attest/release lifecycle), `attested_execution_components` (opaque adapter-owned SHA-256 evidence for exact OPSD execution identity), `volatile_command_values` (command options whose VALUE is transport rather than identity — name `--daemon-socket` and a restart that moves the socket keeps the same `execution_sha256`, which matters because an OPSD run refuses every episode attested with a different one), `rules` (your Product's workflow rules, declared once after registration), and `on_event` for a synchronous event callback — `claim_empty` versus `claim_failed` is how you tell an empty queue from a broken route.

**Wire `on_event` in production.** It is the only way the delivery path is visible: without it, a claim loop that is failing every request, a heartbeat that has stopped renewing, and an idle queue all look identical from the outside. That is not hypothetical — it is how a week of rollouts that produced nothing at all went unnoticed.

**Your agent must sample through an OpenAI-compatible client**, because the per-rollout gateway speaks that API. Provider variables we cannot point at it are stripped from the child, and `serve()` warns at startup if it finds any.

<details>
<summary><b>Agent discovery</b> — what is sent, and how to turn it off</summary>

<br/>

Once at startup the SDK reads the *shape* of the agent you handed `serve()`: system prompt (the registration projection is truncated at 20k, while an available full observation is hashed before projection), tool names/descriptions/JSON Schemas, provider and model name, sub-agents to depth 4, and the framework matched. **Never sent:** your tools' source or return values, your credentials, your data, or anything observed during a rollout. An agent nothing can read — a custom class, no framework the SDK knows — declares itself with `describe={"system_prompt": ..., "tools": [...]}` (the tools you already send the model); what you declare wins over reflection, and it never anchors an execution identity. `describe={"api_spec": "https://…/openapi.json"}` (optional) tells the platform where the agent's API spec is published — a URL it fetches, never the document — so its tools are matched to the operations they call; it is not part of the description. Turn it off with `fw.serve(..., introspect=False)` or `PERCEPTEYE_INTROSPECT=0` — and only a deliberate value (`0`, `false`, `no`, `off`) disables it, so a typo leaves it on. Disabled, unreadable, or lossy discovery produces no affirmative `agent_fingerprint.execution_sha256`, so an OPSD consumer fails closed.
</details>

<details>
<summary><b>OpenTelemetry</b> — optional, egress only</summary>

<br/>

`pip install "agent-flywheel[otel]"` and every outcome is additionally emitted as a span, so it lands in whatever you already run. The extra is the **API only, never the SDK**: this package emits into your registered `TracerProvider` and never installs one. Spans carry the GenAI semantic conventions plus `percepteye.tool.outcome`, and an `unknown` leaves the span status unset.
</details>

## 🛠 Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev,adapters-test,otel,otel-test]"
.venv/bin/pytest
./scripts/cross_language_abi_check.sh     # the cross-language contract, both ways
```

The last one is **not** the Node package's own suite — that lives in the [Node repository](https://github.com/percepteye-ai/agent-flywheel-node) and runs there with `npm test`. This drives records through the Node writer and asserts the Python `Trajectory` reads them back with the same meaning, which is the half only this repo can check. **It needs a Node checkout**: point `PERCEPTEYE_NODE_SDK` at one, or keep it as a sibling directory. Without one it prints `SKIPPED` and exits 0, and the cross-language tests in the suite above skip with it.

2433 tests, and CI permits **zero skips** — a skipped test and a passing test look identical in a green check mark. CI names `PERCEPTEYE_NODE_SDK` and `PRIME_AGENT_PACKAGE_ROOT` and installs both, so neither the cross-language half nor the tests that execute the real `prime-agent` binary can go green by skipping there. Other jobs assert that a bare install still works on Python 3.10→3.13, that the runtime dependency list never grows past `httpx`, and that the Node SDK never drifts from the Python reader.

[`schema/flywheel-1.json`](https://github.com/percepteye-ai/agent-flywheel/blob/main/schema/flywheel-1.json) is the wire contract and this repository owns it. Absence is never collapsed into zero: `tool_calls=None` means "I did not report tool calls"; `[]` means "I observed zero", a positive claim. The animations above are generated, not drawn — [`docs/assets/render.sh`](https://github.com/percepteye-ai/agent-flywheel/blob/main/docs/assets/render.sh) rebuilds them.

---

<div align="center">

**Your agent already does the work. Let it learn from it.**

[![Connect your agent at launch.percepteye.ai](https://img.shields.io/badge/connect_your_agent-launch.percepteye.ai_%E2%86%92-10b981?style=for-the-badge&labelColor=0f172a)](https://launch.percepteye.ai/onboard/agent-sdk)

</div>

---

**Contributing** — issues and PRs welcome; a new adapter must not import its framework at module scope, must report `unknown` rather than guess, and must fail loudly at bind time. ·
**Security** — please report vulnerabilities privately to **security@percepteye.ai**. ·
**License** — [MIT](https://github.com/percepteye-ai/agent-flywheel/blob/main/LICENSE) © PerceptEye.
