# Changelog

What changed in `agent-flywheel`, by release. The Node SDK,
[`@percepteye/agent-flywheel`](https://www.npmjs.com/package/@percepteye/agent-flywheel),
ships the same version number in the same release. Commit hashes are this
repository's.

## 0.6.6

Both SDKs, same changes.

### Added

- **The agent's code root is said and can be pinned.** Registration digests
  every code file under the nearest project marker above the entrypoint
  (`agent_code_sha256`); in a repository whose agent has no marker of its
  own that is the whole repository, and nothing said which tree was read.
  `serve()` now logs the root, how it was decided and how many files it
  covered, and you pin it with `serve(agent_code_root=...)` (Node: the
  `agentCodeRoot` setting) or `PERCEPTEYE_AGENT_CODE_ROOT` in both SDKs. A
  pinned root that does not exist stops before anything connects.
  (8347167; Node cff17c2)
- **A rollout with no policy-call count says why.** It carries an
  `llm_calls_uncounted` event naming what was counted and what was not: a
  model client sending through a transport the SDK cannot observe, a
  command (its own process), or a child that never counted a call.
  (8347167, e5ff409; Node cff17c2)
- **Calls still in flight when the agent ends are named.** They were not
  answered by then, so they are not in `llm_call_count`, and the rollout
  carries an `llm_calls_in_flight` event saying how many. (694e734, 71dfbd1;
  Node b307794, 43b797f)

### Changed

- **One counting rule in both SDKs.** A policy call is counted when it was
  answered below 400. A call refused or never answered is not counted and no
  longer voids the calls that were, so a rollout with one refused call is
  no longer held out of training when its count agrees with the control
  plane's. Statuses are read by one rule in both SDKs. (3a57062, 824d12a;
  Node 77bebd0)
- **Customer contract 1.66.0** (`agent_flywheel.customer_api`, Node
  `@percepteye/agent-flywheel/customer-api`; was 1.64.0). One code a
  training run is stopped by joins `TRAINING_REFUSAL_CODES`:
  `model_serving_image_unavailable` (503, the platform's: no serving image
  the platform runs serves the model's base architecture). 1.65.0's one
  code answers an operation this SDK does not call. A client of this
  version needs a server of 1.66.0 or later.

### Fixed

- **Calls through httpx2 are counted** (openai 3.x, anthropic 2.x): httpx
  and httpx2, sync and async, and requests are patched from one table.
  The Node SDK counts below the client (the undici and `node:http`
  diagnostics channels), so a client built before `serve()` is counted.
  (8347167; Node cff17c2)
- **A killed child's count survives.** A child killed at its deadline, or
  that crashed or lost its lease, kept its count in memory and the rollout
  went out with none. It now keeps `policy_calls.json` current as each call
  lands, and the parent reports it. The file is the SDK's bookkeeping and
  is never collected as an artifact. (3a57062, 824d12a)
- **Checks survive the deadline cut.** `record_check()` (Node
  `recordCheck()`) appends to the rollout's `checks.jsonl` as it lands, and
  every exit reads it when the output states none; an unreadable line is
  counted in `checks_dropped`. A rollout cut off at its deadline states
  termination `time_limit`, keeping any termination the agent stated in the
  detail. The deadline cut also reports the calls answered up to the cut.
  (8347167; Node cff17c2, 77bebd0, 691f82d, 576e0c4)

## 0.6.5

Both SDKs, same changes.

### Added

- **A tool call can state its own effect: `read_only`**
  (`record_tool_call(..., read_only=True)`, `ToolCallOutcome.read_only`;
  Node `recordToolCall({ ..., readOnly: true })`). `True` the call changed
  nothing, `False` it may have changed state; left out, the call is
  classified by its tool's declaration or its name, and one that cannot be
  shown to be a read is treated as a write. A tool that both reads and
  writes (`call_tool(name=..., args=...)`) can only be classified by the
  call. Carried on the wire, the trajectory file, the export and the
  published schema (`ToolCallRecord.read_only`); a value that is not a
  boolean is refused. (5745712)
- **Registration sends `agent_code_sha256`**: the digest of the agent's own
  code (its entrypoint's module tree: source and prompt templates, with
  manifests, installed code, environments and the SDK itself left out).
  Mission Control keys a measurement of the agent on it, so the same agent
  served by a newer SDK release or at another concurrency is still the same
  agent. Absent when the entrypoint's file cannot be found or the tree is too
  large; Mission Control then keys the agent by its description alone, as
  before. (76e632b)

### Changed

- **Customer contract 1.64.0** (`agent_flywheel.customer_api`, Node
  `@percepteye/agent-flywheel/customer-api`; was 1.58.0). Two codes a
  training run is refused or stopped by join `TRAINING_REFUSAL_CODES`:
  `opsd_arm_refused` (409: the corpus's starting arm was refused by the
  grader's acceptance rule before the rollout, the platform's to
  investigate) and `gpu_runtime_params_unread` (500, the platform's: on
  PerceptEye's GPUs, a model of 4B parameters or more whose host recipe
  sealed no parameter count). Everything else 1.59.0-1.64.0 added is a
  response field passed through as returned or a refusal of an operation
  this SDK does not call. A client of this version needs a server of 1.64.0
  or later, which `launch.percepteye.ai` serves.

## 0.6.4

Folds in 0.6.3 (never tagged). Both SDKs, same fix.

### Fixed

- **An episode that hangs up on a gateway that never answers no longer
  leaks descriptors** (Python `gateway_relay`, Node `gateway-relay.js`).
  The relay waits on the gateway without a timeout, so when an agent gave
  up on a call -- its own call timeout, or killed at the episode's end --
  and the gateway never answered, the relay kept the agent's socket, the
  gateway's socket and (Python) a thread for the life of the process. Found
  looking for why tau3-po-agent (0.6.1, concurrency 48) reached 1,013 of 1,024 descriptors
  in 35 h, then 96 episodes died `flywheel_crash: OSError: [Errno 24] Too
  many open files`. Which descriptors prod held was not yet read when this
  shipped. The relay now ends a call whose agent has hung up, and
  (Python) closes a kept-alive connection idle for 75 s, the edge's own
  keep-alive. Reproduced before the fix: 2 descriptors held per hung-up
  call, never released.

### Added

- **Every heartbeat carries a `process` gauge**: `open_fds`, `fd_limit`
  and `threads` (each where the platform can read it), and the SDK logs a
  warning once open descriptors pass 80% of the limit, so running out is
  seen before it costs episodes.

## 0.6.3

### Fixed

- **The gateway relay no longer prints a traceback when an episode hangs up
  first** (Python `gateway_relay`; the Node relay already passed these
  silently and now has a test holding it there). An episode whose own
  call timeout fired before a slow gateway answer arrived left the relay
  writing to, or reading from, a closed socket: socketserver printed a
  `BrokenPipeError`/`ConnectionResetError` traceback per request,
  which read as an agent hang (τ³, 2026-12-03). It is now one log line; the
  answer had no reader either way.

## 0.6.2

A claim answered 429 is backpressure, not a failure. Both SDKs, same rule.

### Changed

- **A 429 on claim is an empty batch with the server's window** (Python
  `AttachTransport.claim`, Node `transport.claim`). Mission Control now holds
  an agent's running episodes at what the serving model's live load allows
  and answers a claim over that width `429` with a jittered `Retry-After`
  and the exact window as `detail.poll_after_ms` (2026-12-03: τ³ af741d33
  claimed 48 episodes against a KV pool measured for 32). The claim returns
  no work at once and the loop waits that window while it harvests finished
  rollouts; before, the client slept inside the claim, retried it in place
  up to four times, then reported `claim_failed`. Never counted toward the
  delivery brake. Backward-compatible: a control plane that never answers
  429 sees no change.

## 0.6.1

A run cancelled under the flywheel no longer stops it claiming. Both SDKs,
same rule.

### Fixed

- **A cancelled run's late reports never stop the flywheel claiming**
  (Python). Cancelling a run abandons its open rollouts, and every result the
  agent then delivers for them is answered `409 {"error": "late_report",
  "recorded": true}`: kept on the row, not counted. 0.6.0 counted each as a
  permanent refusal, so three in a row tripped the delivery brake and the
  flywheel stopped claiming the NEXT run's work (2026-12-02: one cancel
  stopped both agent processes). A recorded late report is now a delivered
  outcome -- settled like a delivery, the brake's count starting over, and
  reported as `rollout_reported` with `late_report: true` -- and no 409 (a
  late report the row could not keep, a `result_conflict`) counts toward the
  brake: each is one rollout's state, never the flywheel's configuration. A
  configuration refusal (a key missing `rollout.report`) still brakes.
- **A recorded late report is delivered, not retired as refused** (both
  SDKs). It used to leave the outbox as `*.refused-409` with a warning that
  the result had been refused.

### Added

- **`TransportError.body`** (both SDKs): the control plane's answer, parsed,
  when it answered a refusal with a JSON object; `None`/`null` otherwise.

## 0.6.0

Trace-first prompt optimization (design 2026-11-21): Mission Control improves
an agent's prompt from its traces alone -- no GPU, no logprobs, closed models
included. This release gives it the whole trace, the user's feedback on each
turn, and a way to ship tool-description edits with an approved prompt. Both
SDKs, same behaviour.

### Added

- **A rollout's model calls ride out a Mission Control restart**
  (`gateway_relay`, both SDKs). The runner hands the agent a local relay
  address for its gateway (`OPENAI_BASE_URL` and the rest, the hosted-model
  route, the model-call counter: one address) and forwards each request
  unchanged, retrying ONLY what says Mission Control is not there -- a
  refused, reset or dropped connection before a response, or a 502/503/504
  that is not its own JSON answer -- for at most 180 s and never past the
  rollout's deadline. Mission Control's own refusals are relayed at once and
  a response that started streaming is never retried. A deploy used to cost
  every episode with a call in flight (46 at one, 2026-12-01). On by default;
  `PERCEPTEYE_GATEWAY_RELAY=0` turns it off; a gateway reached through a
  proxy keeps the direct address.

- **`opsd_base_needs_dequantization`** joins `TRAINING_REFUSAL_CODES` (both
  SDKs): a base stored in a format the GPU host trains only once dequantized
  (NVIDIA ModelOpt NVFP4 / FP8), reached before its conversion -- 409,
  retryable, the platform's. Mission Control's hill climb door converts such
  a base first and returns the conversion as the hill climb's parent, so a
  launch through `POST /hillclimbs` does not normally see it (control plane
  1.58.0).

- **One-line model-client wrappers.** Python `wrap_openai`, `wrap_anthropic`,
  `wrap_gemini`; Node `wrapOpenAI`, `wrapAnthropic`, `wrapGemini`. Each patches
  the client in place and returns it: OpenAI Chat Completions and Responses,
  Anthropic Messages, Gemini `generate_content` (and its stream and `aio`
  twins), streamed or not. Inside a production turn whose agent may upload
  model content, every call records one `chat` operation on the turn's model
  boundary -- what it was sent and what it answered. They observe only: the
  request is passed on as given, the response (Node: the same promise, and the
  same stream object) comes back as received. The shared
  `model_wrappers.json` fixture holds both SDKs to the same operation, byte for
  byte.
- **Feedback on a production turn reaches Mission Control.**
  `report_turn_feedback(signal, turn_id=...)` / `reportTurnFeedback(signal,
  {turnId})` now uploads over the SDK's own transport (`POST /turn-feedback`
  takes a production turn by its `turn_id`), as well as recording the event
  on the turn's trace for an OTLP export. It returns the id once queued or
  recorded. The published `TurnFeedback` schema names the turn exactly one way:
  `episode_id` and `turn_index`, or `turn_id`.
- **Tool descriptions approved with the prompt.** `/prompt/current` may serve
  `tool_descriptions` (`{tool_name: description}`) beside the text.
  `prompt_decision()` / `promptDecision` expose them as `tool_descriptions`,
  only when the decision applies, whole or not at all (an absent or malformed
  overlay is none). A turn applies them: Python `attach().turn(prompt=decision)`
  scopes them, the ADK adapter applies them to the declarations it sends, and
  `apply_tool_descriptions(tools)` copies LangChain tools with them; Node's
  `fw.turn()` hands `t.toolDescriptions` / `t.toolDescription(name, yours)`,
  the AI SDK middleware applies them (`transformParams`), and
  `applyToolDescriptions(tools)` from `/langchain` copies LangChain.js tools.

### Changed

- **`CUSTOMER_CONTRACT_VERSION` is 1.58.0** in both SDKs. 1.55.0-1.57.0 add
  only response fields both SDKs already pass through as returned
  (`prompt_optimization.needs` `recorded_traces`, eligibility's
  `trainable_model_notes` / `trainable_models_catalog`, a certification's
  `statistical_caveat`, a result's `promotable`); 1.58.0 adds a model
  selection's `base_treatment` and the refusal above.

### Fixed

- **A result the control plane could not take is resent within seconds,
  even while every slot is busy** (both SDKs). A held result was retried
  only in front of the next claim -- when a slot freed -- with a backoff of
  10 s growing to ten minutes, so a result that finished near its deadline
  while the control plane restarted landed after whoever was waiting for it
  had stopped. A background flush now resends it after ~2 s, backing off to
  30 s at most, under every rule that already held a result back (a lost
  lease still waits for its rollout's deadline). A refusal only a person can
  fix (401, 403) keeps the long backoff.

- **A restart hands back the rollouts the process was running** (both SDKs).
  Lease tokens lived only in memory, so a runner that died mid-rollout left
  every rollout it held claimed -- unclaimable by anyone -- until its lease
  lapsed, up to 30 minutes later, by which time many were past their
  deadline and were retired instead of run. Each claimed lease is now written
  down under `$PERCEPTEYE_HOME/leases/<agent>/` (beside `credentials.json`,
  0600 in 0700 directories, never under `artifacts_dir`) and removed when the
  rollout settles. The next start, before it claims anything, abandons every
  rollout a process that is gone still held (`flywheel_crash`, so the control
  plane requeues it at once). A lease whose holder may still be running --
  another live process on this host, a runner in this process, another host
  -- is left alone; one past its deadline, or whose result is already in the
  outbox, is dropped without a call. New `on_event` kinds:
  `lease_handed_back`, `lease_hand_back_failed`, `lease_unrecorded`.

- **Node: a turn's whole multi-step trace is captured.** `fw.turn()` with the
  AI SDK middleware or the LangChain.js callbacks recorded ONE chat call per
  turn -- the first model input against the final answer, with no tool call
  and no tool result. Every model call (input, output, tool calls) and every
  tool execution is now recorded as it happens, as the Python adapters do.
- **Node: a rewritten prompt no longer loses the run.** OpenClaw's model
  boundary was dropped whenever the prompt the model saw was not the stored
  user text with a prefix; the prompt is now found by its place after the
  run's history, and a message steered in mid-run is still refused.

## 0.5.0

### Added

- **A customer can report how a turn or a conversation actually turned out.**
  Python: `Attachment.report_outcome(outcome, turn_id=, conversation_id=,
  value=, note=, occurred_at=, outcome_id=)`. Node: `reportOutcome(outcome,
  {turnId, conversationId, value, note, occurredAt, outcomeId})` on the capture
  handle `register()` returns. Both SDKs, same behaviour:
  - **Vocabulary.** `outcome` is one of `resolved`, `escalated`, `reopened`,
    `abandoned`, `thumbs_up`, `thumbs_down` (`PRODUCTION_OUTCOMES`), naming a
    turn, a conversation, or both. Anything outside it, or a value the wire
    cannot carry, raises `InvalidOutcome` at the call, capture on or off:
    `occurred_at` must be a time that exists (not `2026-02-30`, not `T24:00`,
    ASCII digits) and `value` a finite number the wire's float holds.
    `note` is at most 1,000 characters. Each report is recorded; none replaces
    another.
  - **Idempotency.** `outcome_id` / `outcomeId` is the report's idempotency
    key: omitted, one is minted; pass your own stable id to collapse your own
    retries of the same report.
  - **Offline queue.** Each outcome waits as one file in the capture directory
    (`.outcome.<digest>.json`), is uploaded off the caller's thread with the
    turns' flush, and is retried across restarts until Mission Control
    acknowledges it, for at most a week (the week runs out on every flush,
    whatever consent says). A 4xx about the records (400, 409, 413, 422 ...)
    is final for them: the batch is split until the refused records stand
    alone, the rest are sent at once, and each refused record is dropped
    with a warning naming the control plane's cause, so one bad record never
    holds back the good ones beside it. When both halves of a split are
    refused alike (same status, same words) the refusal was of the batch --
    a control plane on another contract minor, a proxy -- so the outcomes
    stay for a later flush and the cause is said once. A 413 is about the
    body's size, never the batch, so it is split on until the parts fit; a
    record too large even alone is dropped with a warning naming the 413 and
    its size. Splitting is bounded at 32 requests a flush.
  - **Consent.** It is sent on exactly the terms a turn is: a no-op (returns
    `None` / `null`, keeps nothing) once Mission Control has said production
    capture is not enabled for the agent, and a 403 from the intake stops
    outcomes as it stops turns. Reported while that answer is still unknown
    (the registration that asks failed on a blip), the outcome is kept, and
    reporting it starts the flush that asks again; at most 1,000 of the
    outcomes that wait on that answer are kept while it is unknown, oldest
    dropped first with a warning that says the control plane has not answered
    (an outcome naming only an episode does not wait on it, and is never
    counted or dropped by this bound). A 401, 403 or
    404 on the verdict read, or an answer with no verdict in it, is an
    answer: no.

- **An outcome can name the episode it is the outcome of, and one turn of an
  episode can be given feedback.** Both SDKs, same wire, same refusal text.
  - **Episode join.** `report_outcome(..., episode_id=)` /
    `reportOutcome(outcome, {episodeId})`. The episode id is the one the
    platform gives the agent with each served episode
    (`current_rollout_id()` / `currentRolloutId(ctx)` on what the Node
    plugin's `register()` returns, asked with the host context of the session
    running the episode). An outcome names a
    turn, a conversation, an episode, or any of them together; published as
    `episode_id` on `ProductionOutcome`. Mission Control keeps it beside that
    episode's evidence as a weak reading.
  - **Per-turn feedback.** Python: `Attachment.report_turn_feedback(signal,
    *, episode_id, turn_index, occurred_at=, feedback_id=)`. Node:
    `reportTurnFeedback(signal, {episodeId, turnIndex, occurredAt,
    feedbackId})` on the capture handle. `signal` is one of `accepted`,
    `corrected`, `repeated`, `escalated`, `abandoned`
    (`TURN_FEEDBACK_SIGNALS`); anything else raises `InvalidFeedback` naming
    the five. `turn_index` is a whole number from 0 to 100000. Sent to
    `POST /turn-feedback` in batches of at most 64 (`TurnFeedback`,
    `TurnFeedbackBatch` in the published schema); `feedback_id` is the
    idempotency key. Queued one file each (`.feedback.<digest>.json`), sent
    off the caller's thread, retried across restarts for at most a week, at
    most 1,000 waiting.
  - **Consent.** Neither is end users' production traffic: an outcome naming
    only an episode, and all feedback, are sent without production capture
    being enabled. An outcome that also names a turn or a conversation is
    sent on the turn's terms, as before.
  - **Older control planes.** One that predates `episode_id` ignores the
    field. One that refuses an episode-only outcome for want of capture
    consent (403) is said once; those outcomes stay on disk and no more are
    queued by that process. One without `/turn-feedback` (a 404 or 405) is
    said once; waiting feedback is dropped and `report_turn_feedback` returns
    `None` for the rest of the process. A 403 (a key without the scope) is
    also said once and stops sending, but keeps what is waiting on disk; a
    401 or 410 keeps it for a later flush. A report refused alone -- in a
    4xx, or by name inside a 200 -- is dropped alone, named once in the
    control plane's own word, and the rest of its batch is sent. A control
    plane whose episode intake is switched off answers 503 with a
    Retry-After: the request is retried as the header says, and what is
    waiting stays for a later flush. Nothing raises into the agent's loop.
  - **Feedback on a production turn.** `report_turn_feedback(signal,
    turn_id=)` / `reportTurnFeedback(signal, {turnId})` names a production
    turn in place of an episode's. It is an event on that turn's trace,
    through the customer's TracerProvider: a span `percepteye.turn.feedback`
    of its own trace, linked to the turn's spans (an ended span takes no
    event) and carrying `percepteye.turn.id`, with the event
    `percepteye.turn.feedback` at `occurred_at` (to the nanosecond), its
    `percepteye.turn.feedback.signal` and `percepteye.turn.feedback.id`.
    Nothing is queued for `POST /turn-feedback`, which takes an episode's
    turns only; the id is returned once the span is recorded, `None` /
    `null` when nothing records it. Same vocabulary and refusals; naming a
    turn both ways is refused. `tests/fixtures/turn_feedback_span.json` is
    the export, byte-equal in both SDKs.
  - **Text the wire can carry.** An id (outcome, turn, conversation, episode,
    feedback) or a note holding a lone surrogate is refused at the call
    (`InvalidOutcome` / `InvalidFeedback`; a turn id is not used), as the
    control plane's parser refuses it at the wire.

- **The customer-API client speaks customer contract 1.54.0** (it declared
  1.31.0 while Mission Control published 1.50.0). Both SDKs, same surface:
  - `training_eligibility(training_location=)` / `trainingEligibility({
    trainingLocation })` asks what a run could train on `platform_pool` or
    `platform_gpu` (1.50.0); the answer's `training_locations` names the place
    it is for and, on our GPUs, how many hosts are free.
  - `CustomerRefusal.detail` is the refusal's own evidence (`waiting_on`,
    `host_prompt_fit`, a diverged train's `learning_rate`, `cause`,
    `chosen_model`), `None` / `null` when it carries none.
  - The refusal codes 1.32.0 through 1.49.0 published, exported by group:
    `ATTACK_REFUSAL_CODES` adds `attack_unmeasured_undisclosed`;
    `PROMPT_RUN_REFUSAL_CODES` adds `prompt_objective_unprepared`,
    `prompt_evolution_refused` and `prompt_model_unreachable` (1.40.0's three
    codes for the platform's own prompt-optimization host are not carried: the
    platform's fault, and a refusal by one still raises `CustomerRefusal` with
    its code);
    new `CYBER_REFUSAL_CODES` (why a cyber choice cannot apply) and
    `TRAINING_REFUSAL_CODES` (why a train is refused or stopped).
  - New `AGENT_REFUSAL_CODES` (1.51.0): why a round with your agent is refused
    before anything is spent -- `practice_rollouts_not_enabled` (its **Allow
    practice runs** switch is off), `practice_needs_a_training_process` (no
    `serve()` process runs it with `PERCEPTEYE_AGENT_MODE=training`),
    `model_content_capture_not_enabled`, `flywheel_no_task_source`,
    `flywheel_product_undeclared` and `invalid_flywheel_spec`; and
    `TRAINING_REFUSAL_CODES` adds `base_model_unresolvable`,
    `destination_algorithm_unsupported` and `provider_checkpoint_not_owned`
    (403). Mission Control refused with each before its contract listed them;
    1.51.0 publishes them, all the customer's to fix (422 unless stated).
    `RUN_LIST_REFUSAL_CODES` adds `launch_input_requires_platform_operator`
    (403, new in 1.51.0): a hill climb request naming an input only a
    platform operator may set (the experiment-only `environment_task_grader`,
    which left the `POST /hillclimbs` request's schema; neither SDK ever
    sent it), and `code_sandbox_not_configured` (503, not retryable) and
    `code_sandbox_unreachable` (503, retryable), both the platform's (new in
    1.51.0): a launch of a coding agent whose own code runs on the platform,
    refused before any run exists when the deployment has no isolated
    sandbox for that code or its sandbox is not answering. The other
    fourteen codes 1.51.0 added or published are not
    carried: the operations that answer them (a Decision's answer, eval-set
    comparisons and saves, observability sources, serving an artifact, a
    champion's rollback) are ones neither SDK calls or documents, and a
    refusal by one still raises `CustomerRefusal` with its code.
  - `TRAINING_REFUSAL_CODES` adds 1.52.0's `hillclimb_start_invalid` (422)
    and `base_merge_failed` (502, the platform's) -- a hill climb started from
    a model the organization already trained -- and 1.54.0's
    `authority_ruling_requires_org_admin` (403): a ruling on the reward plan's
    Decision by anyone but an org admin. Each run `list_runs` / `listRuns`
    returns carries 1.53.0's `latest_activity_at`, `latest_status`,
    `attempts`, `best_measured` and `measured` (`None` / `null` where they do
    not apply).
  - Documented response fields: a run's `objective`, `security_mode`,
    `base_model`, `benchmark_eval_set_id`, `algorithm` and `owner_run_id`;
    eligibility's `flash_reinforce`, `opsd.trainable_models` and
    `training_locations`; a hill climb's security `base`, `checkpoints`,
    `external_benchmarks`, `benchmark_coverage` and `capability`.

- **A rollout's report can say what the agent's own environment checked, how
  the episode ended and which seeds it ran under.** Three optional parts on
  the report, both SDKs, same words (`schema/flywheel-1.json`:
  `ReportedCheck`, `ReportedTermination`, `ReportedSeeds`):
  - `checks`: rows `{id, status, value, basis, required, establishes}`. A
    report carries the first 200; stating more is not an error, and the
    report says how many it left behind in `checks_dropped`. `status` is one of `measured`, `unavailable`, `error`,
    `abstained`, `not_applicable` (`CHECK_STATUSES`); only a measured check
    carries a `value`, so a check that could not run is never a zero.
    `establishes` is one of `CHECK_ESTABLISHES`.
  - `termination`: `{class, detail}`, the class one of `completed`,
    `turn_limit`, `token_limit`, `time_limit`, `error`, `cancelled`
    (`TERMINATION_CLASSES`). It is a statement: whether the ending was the
    model's doing is decided by Mission Control from its own records.
  - `seeds`: `{environment, sampling}`, each a string of 1 to 128 characters
    or an integer a JSON number carries exactly (at most 2^53 − 1 in
    magnitude; `7.0` is 7). One rule in both SDKs.

  Python: `RolloutOutput(checks=, termination=, seeds=)`. Node: `checks`,
  `termination` and `seeds` on the report object. Either: the same three keys
  in `$PERCEPTEYE_TRAJECTORY_DIR/outcome.json`, which the Python runner reads
  for a command agent and the Node plugin reads (and removes) when it drives a
  rollout, by one set of rules -- `reward` and `success` included, `NaN` and
  `Infinity` read as null. A malformed part raises `ContractViolation` /
  `ContractError` naming the row and field when converted directly; in
  `outcome.json`, and in a report about to be sent, it is left out alone with
  a warning and the outcome is still reported. When the part left out is the
  checks, `checks_dropped` counts them, so the stored episode says they are
  missing. A Mission Control that predates these keys ignores them.

### Changed

- **Eligibility's `security` is documented as it is served since 1.44.0:**
  `default` is `off` (cyber is a choice) and `measurement_funding` is
  `run_quote`. The client's docs said `platform`; the client never rewrote the
  value.
- **`LeaseLost.status_code` is 410** (it was `None`), as the Node SDK's
  `statusCode` has always been, so a caller reading the status of a 410 sees
  it -- the outcome upload reads a 410 as a refusal of the route, keeping the
  outcomes, not as a blip that tries every batch.

### Requires

- **Every customer-API read works against Mission Control 1.30.0 or newer**,
  as before. `training_location` / `trainingLocation` needs 1.50.0: an older
  server ignores the query and answers for the organization's own setting, so
  the client raises `CustomerContractTooOld` (a `ConfigurationError`) rather
  than return an answer for a place you did not ask about.
- **Mission Control must serve `POST /api/flywheel/v1/outcomes`.** Against an
  older server the upload answers 404, a refusal of the route and not of the
  records: the outcomes stay queued, the flush says so, and they are retried
  for up to a week, then dropped with a warning (`N reported outcome(s) could
  not be delivered for a week and were dropped.`).

## 0.4.0

### Changed

- **An unset `PERCEPTEYE_AGENT_MODE` now means `production`; training is an
  explicit choice.** `serve()` with no mode set prints its production line and
  returns without opening a connection. Set `PERCEPTEYE_AGENT_MODE=training`
  on the process meant to run practice tasks. Both SDKs, same default.
- **Practice takes two switches, and the SDK names the one that is off.** At
  training-mode registration, when the agent's **Allow practice runs** switch in
  Mission Control is off, `serve()` (Python) and the rollout runner (Node) say so
  in one line. Mission Control in turn refuses a practice round with
  `practice_needs_a_training_process` when no training process has checked in.

### Added

- **An environment-backed agent knows the task it was handed:**
  `current_task_id()` / `PERCEPTEYE_TASK_ID`, and a rollout's tool spans carry
  that task id in both SDKs.
- **A rollout can reach non-policy models:** `hosted_model_url(provider)` /
  `PERCEPTEYE_HOSTED_URL`.
- **A command agent reports its own grade** by writing
  `$PERCEPTEYE_TRAJECTORY_DIR/outcome.json`.

## 0.3.0

### Added

- **`agent-flywheel login --agent-id X` gets an agent its key without leaving
  the terminal.** It starts the control plane's device login for that one agent,
  prints a short code, opens launch.percepteye.ai with the code filled in, and,
  once a person signs up or signs in and clicks Approve, stores the returned
  `pefw_` key in `$PERCEPTEYE_HOME/credentials.json` (0600, written atomically,
  the file and format the Node SDK shares). `agent-flywheel logout` forgets it.
  An explicit `api_key=` wins, then `PERCEPTEYE_API_KEY`, then the stored key for
  that agent on that control plane; `serve()`, `attach()`, `current_policy()`,
  `current_prompt()` and `policy_source()` say once when they use a stored key.
  A stored key is consent to send, exactly as the variable is.
- **`serve()` offers a key in a terminal.** With no key and a person at the
  terminal, it asks `Create one now (free)? [Y/n]`, runs the same device login,
  and carries on with the new key. It never asks in CI, with
  `PERCEPTEYE_NO_PROMPT=1`, or without a terminal; there it raises as before.
- **Neither SDK sends a `pefw_` key in a request body:** any it finds is
  replaced with `pefw_[REDACTED]`.

### Changed

- **Every refusal a missing key causes says where a key comes from.**
  `serve()`'s error, the `current_policy()`, `current_prompt()` and
  `policy_source()` warnings, `attach()`'s `upload_refusal`, and
  `agent-flywheel install-hooks` / `status` now name `agent-flywheel login` for
  a known agent and end with "sign up free at
  https://launch.percepteye.ai/onboard/agent-sdk and connect this agent to get
  its key". They named only `PERCEPTEYE_API_KEY` before. The address is
  `agent_flywheel.control_plane.SIGN_UP_URL`, the Node SDK's byte for byte.
- **The README leads with both halves:** the SDK and the hosted control plane
  that issues its key, with screenshots of connecting an agent, and a
  Quickstart whose first step is getting the key. It no longer says
  `PERCEPTEYE_CONTROL_PLANE_URL` is required: it has had a default since 0.2.0.
- **The README's figures and links are absolute URLs,** now that the
  repository is public, so this page on PyPI shows them for the first time.

## 0.2.0

### Added

- **The control-plane URL has a default**, as it already had in the Node SDK:
  the `control_plane_url=` given in code, then `PERCEPTEYE_CONTROL_PLANE_URL`,
  then `https://launch.percepteye.ai/api/flywheel/v1`, each trimmed and a
  blank one falling through, through one resolver
  (`agent_flywheel.control_plane.resolve_control_plane_url()`, beside
  `DEFAULT_CONTROL_PLANE_URL`) that every reader uses, the goose hook and the flywheel key's home
  included. `serve()` no longer refuses a missing URL, and the key is the one
  thing that can be missing. `agent-flywheel install-hooks` and `status` name
  the URL they resolved to. (from 5e91987)
- **What the model saw, under a consent tier of its own.** With an operator's
  model-content grant for the agent, the LangChain and Google ADK adapters
  observe each model call inside an `attach()` turn — system instructions, the
  whole input, the tool definitions offered, the answer — and every tool's
  result, and the turn uploads it as one OpenTelemetry GenAI trace
  (`genai_trace`). Off by default and observe-only; without the grant nothing
  of it is recorded, not even to disk, and recording stops when the control
  plane refuses a trace for a turn it can attribute to no Product. Both SDKs
  read a refused turn batch the same way. (ba0df5a, c5d6fae, fa8318b; merged
  in aded8af)
- **`rules=` on `serve()` and `attach()`** declares the Product's workflow
  rules once, after the registration. `None` sends nothing and `[]` retracts. A
  refusal costs only the rules, a slow rulebook route never holds back startup,
  and a failure says "not registered" only when that is known. (ffeb5f6,
  1fa1dd3, f1e97e3)
- **A withdrawn model is given back.** When the control plane moves an agent
  back to a base arm with nothing to serve — no champion, no endpoint of the
  customer's own — it answers `withdrawn: true`, and `policy_source()` reverts
  to the snapshot it was constructed with, the agent's own configuration,
  reporting it once as `changed`. It used to read that answer's null endpoint
  as "keep what you run" and stay on the candidate a person had rolled back. A
  null endpoint without the flag still keeps the last configuration.
  `is_withdrawn()` is exported, and `endpoint_kwargs()` refuses a withdrawn
  answer before any endpoint beside it, as the Node SDK does. The snapshot
  says so in its own field, `PolicySnapshot.withdrawn`, and a withdrawal is
  logged once as a warning naming the control plane's reason, by both
  `policy_source()` and `apply_current_policy()`. **Upgrading:** `on_change`
  now also fires on a withdrawal, with that empty snapshot, so a callback (or
  a turn loop rebuilding on `changed`) that builds a client from the snapshot
  must check `snap.withdrawn` and go back to its own configuration instead of
  building one from empty fields.

### Changed

- **The goose hook claims practice tasks only in training mode.** It claims
  a task on `SessionStart`, and reports the session as its result on `Stop`,
  only when `PERCEPTEYE_AGENT_MODE` resolves to training and the key is set;
  a production install with a key used to lease a rollout into the
  customer's session and POST that session as its result. An unreadable mode
  claims nothing. `install-hooks` and `status` say which applies, through the
  same predicate (`install_hooks.claim_refusal`). (8c9b151)
- **`attach(retention_turns=...)` refuses a value that is not a whole number
  0 or more**, before capture starts, as the Node SDK drops one. (from
  52bec17)
- **A Prime harness snapshot requires its kernel venv** and is refused without
  one, naming why: without it Prime bootstrapped a runtime into the rollout's
  private home at every session start, and the release of that home failed.
  (6379c52)
- **Your flywheel key opens only the control plane's own gateway.** A
  `pefw_` key now goes to an endpoint only when the control plane names
  `PERCEPTEYE_API_KEY` for it and it sits at the origin of your control-plane
  URL (resolved as everywhere else, the default included), as the Node SDK
  already required. It used to be the
  last fallback of the credential order, so it was sent to a provider endpoint
  the control plane named no variable for, to one whose named variable was
  unset, and to a self-hosted box's raw address; and the `api_key=` passed to
  `apply_current_policy()` or `policy_source()` — the key to the control
  plane — beat a provider's own key as an endpoint override. Each of those is
  now not applied, with a warning naming the cause. `endpoint_kwargs()` takes
  `flywheel_key=` and `control_plane_url=` (defaulting to `PERCEPTEYE_API_KEY`
  and the resolved control-plane URL);
  its `api_key=` stays your own credential for the endpoint. An endpoint with
  no `model` is no longer applied, as in Node. **Upgrading:** a production
  agent pointed at a self-hosted endpoint by a control plane without the
  gateway projection keeps its own configuration until that control plane
  serves the gateway URL, rather than sending its key to that box.
- **A `policy_source()` refresh that cannot reach the control plane is a
  failed refresh**: `last_refresh_ok` goes `False` and `stale_for_s` grows
  while the last good snapshot stands. It used to be absorbed as a successful
  answer of nothing deployed, so an outage reported a fresh, healthy policy.
- **A bounded tool or error body keeps both ends** behind a marker that counts
  what it replaced, in every producer — the host recorder, both adapters and
  the parser — and an error body gets the same 4000 characters as output
  instead of 1000. (7e5499a, 202691b, fb4c6d3)
- **Artifacts travel only in the rollout report.** The SDK no longer POSTs each
  artifact to a route the control plane never served. (ef4e1cb, 7b80fec)
- **A rollout's outcome is never lost**: every terminal path reports, and the
  model call that could eat a whole episode is bounded by a ceiling derived
  from the episode budget. (dcd0a6f)
- **A per-process socket no longer changes the agent's execution identity**, so
  restarting an agent no longer invalidates a prepared run. (5ea44cd)
- **The Prime adapter seals its kernel against the serving shell**: it hands
  the sealed kernel to prime-agent as `PRIME_AGENT_KERNEL_PYTHON`; removes
  `PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`, `IPYTHONDIR`,
  `PYTHONEXECUTABLE`, `__PYVENV_LAUNCHER__` and `PYTHONPYCACHEPREFIX` from
  every environment it configures; refuses a kernel venv that cannot import
  `ipykernel` and `rlm` when the snapshot is built; keeps its daemon socket
  within the length a Unix socket can bind; and excludes a rollout whose tool
  call came back as Prime's refusal to start the kernel as
  `substrate_unavailable`. (69bce71, 40a5d6c, f411916, 5689386, f4d98c2,
  7eff63e, f63842d, ad568dc)

## 0.1.2, 0.1.1, 0.1.0

Released before this file existed; see the `v0.1.2`, `v0.1.1` and `v0.1.0`
tags.
