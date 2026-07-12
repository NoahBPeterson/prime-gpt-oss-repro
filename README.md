# Prime Inference drops ~4.5% of gpt-oss-120b Harmony tool calls

**TL;DR.** `openai/gpt-oss-120b` on Prime Inference intermittently returns responses where the
model's tool call never reaches the client — `tool_calls: null`, with the call's arguments
stranded in the `reasoning` field, or the raw Harmony transcript flattened into `content`.

This repro measures **4.5% of calls dropped** (9/200, 95% CI [2.4%, 8.3%]). The identical request
against another `gpt-oss-120b` provider drops **0/200** (95% CI [0%, 1.9%]). Fisher exact
**p = 1.8e-3**.

### Why a "small" per-call rate destroys most rollouts

A dropped call sets `tool_calls: null`, which fires verifiers' `no_tools_called` stop condition and
**ends the agent rollout on the spot**, mid-task. So a rollout doesn't need to survive *one* call —
it must survive *every* call. A healthy AutomationBench rollout makes **~13.6 tool calls** (measured
on the control provider). The chain is only as strong as all of its links:

| per-call drop rate | rollout survives 13.6 calls | **rollout destroyed** |
|---|---|---|
| 4.5% (this repro — mode A only) | 53.5% | **46.5%** |
| 8.5% (production rate, A+B) | 30.0% | **70.0%** |

Measured on a real hosted eval (`lnbxca3lkyag17ede0jl3ap6`, AutomationBench, 600 rollouts,
gpt-oss-120b): per-call drop **8.5%** (443 dropped of 5,228 tool calls), and
**73.8% of rollouts corrupted** (443/600) — against 70.0% predicted. `avg_score` 0.048.
Only **154 of 600** rollouts ever ran to a legitimate finish.

### This repro is a LOWER BOUND

It exercises one fixed 10-message conversation, on which **only mode A occurs** (mode B: 0/200). In
production, mode B accounts for a further ~1/3 of drops, which is why the live rate is **8.5%**, not
4.5%. Treat the 4.5% here as the floor, not the ceiling.

**The model is not at fault** — see "Evidence" below. It emits well-formed Harmony. The server
fails to decode it.

---

## What's here

| script | deps | shows |
|---|---|---|
| `repro.py` | stdlib | **per-call** drop rate: Prime **4.5%** vs control **0%** (n=200 each) |
| `agent_repro.py` | stdlib | **per-rollout** kill rate in a real agent loop: Prime **10%** vs control **0%** |
| `rollout_ab.sh` | verifiers + AutomationBench | the real eval: Prime **50-93%** of rollouts corrupted vs control **0%** |
| `hosted_eval_failing_turns_281.json` | — | raw evidence: all 281 mode-A failures from a 600-rollout hosted eval |

## Reproduce it — per call (30 seconds, stdlib only)

`repro.py` sends ONE fixed 10-message tool-using conversation (`conversation.json`, captured
verbatim from a real AutomationBench rollout) N times and counts dropped tool calls. No eval
harness, no sandbox, no dependencies.

```bash
# FAILS: ~4.5% of calls drop the tool call
python3 repro.py --base-url https://api.pinference.ai/api/v1 --api-key "$PRIME_API_KEY" -n 200

# PASSES: 0% — same script, same conversation, same model, different provider
python3 repro.py --base-url https://openrouter.ai/api/v1 --api-key "$OPENROUTER_API_KEY" -n 200
```

Measured 2026-07-12, back to back:

```
endpoint : https://api.pinference.ai/api/v1        endpoint : https://openrouter.ai/api/v1
requests : 200                                     requests : 200

  tool call returned OK             : 191            tool call returned OK             : 200
  DROPPED - mode A (args in reasoning) :  9          DROPPED - mode A                  :   0
  DROPPED - mode B (raw harmony)       :  0          DROPPED - mode B                  :   0

  >>> TOOL-CALL DROP RATE: 9/200 = 4.50%            >>> TOOL-CALL DROP RATE: 0/200 = 0.00%
```

## Reproduce it — multi-turn agent loop, still stdlib-only (~5 min)

`agent_repro.py` runs a real agent loop (tools simulated in-process) and shows that **one dropped
call kills the whole rollout**. It mirrors verifiers' `ToolEnv`: tool calls → execute → continue;
no tool calls → stop.

```bash
python3 agent_repro.py --base-url https://api.pinference.ai/api/v1 --api-key "$PRIME_API_KEY"      -r 30
python3 agent_repro.py --base-url https://openrouter.ai/api/v1    --api-key "$OPENROUTER_API_KEY"  -r 30
```

Measured, back to back — same loop, same seed, near-identical tool-call counts:

| endpoint | rollouts killed by a dropped call | tool calls executed | per-call drop |
|---|---|---|---|
| **Prime Inference** | **3 / 30 = 10.0%** | 147 | 2.0% |
| OpenRouter (control) | **0 / 30 = 0.0%** | 148 | 0.0% |

**This number is a floor, and here is exactly why.** The simulated tool backend is *too helpful* —
the model finds what it needs and finishes in ~4.9 calls. Real AutomationBench rollouts run ~13.6
calls in genuinely stuck states (searching repeatedly for an endpoint that isn't in the catalog),
and drop at 8.5% per call. Same bug, far more exposure:

| | calls/rollout | per-call drop | rollouts destroyed |
|---|---|---|---|
| `agent_repro.py` (simulated tools) | 4.9 | 2.0% | **10.0%** |
| real AutomationBench (below) | 13.6 | 8.5% | **73.8%** |

By default the loop is seeded from `conversation.json` — a real captured mid-rollout state. Pass
`--from-scratch` to start from a synthetic turn 1 instead; it drops at only ~0.6%, which shows the
failure rate is *state-dependent*, not uniform.

## Reproduce it — the real eval (~10 min)

```bash
PRIME_API_KEY=... OPENROUTER_API_KEY=... ./rollout_ab.sh
```

Runs the same public env (`zapier/AutomationBench`), same model, 30 rollouts per arm. The **only**
difference between the arms is `--provider`. This is the faithful number.

| arm | n | corrupted | tool calls parsed | median turns | mean reward |
|---|---|---|---|---|---|
| `--provider prime` | 30 | **50–93%** (varies by hour) | 48–255 | 2–8 | 0.000–0.043 |
| `--provider openrouter` | 30 | **0%** | 408 | 14 | 0.086 |

Prime's rate is time-varying: 93.3%, then 50.0%, then 31.2% across three runs in one afternoon.
It was never clean.

> Requires **verifiers >= 0.2.0**. Older versions raise `EmptyModelResponseError` on the failing
> turn and *discard it*, destroying the evidence. 0.2.0+ (after PR #1767) keeps the turn, which is
> the only reason this was diagnosable at all.

---

## Evidence: the model emits correct Harmony; the server drops it

Two failure shapes. Both end with `tool_calls: null`.

**Mode A — arguments stranded in `reasoning`.** The server parsed the `analysis` channel, then
botched the channel switch and appended the *commentary* body (the tool arguments) onto the
reasoning text. Real output:

```
...Need to search for campaign enrollment endpoint.{
  "query": "hubspot enroll campaign contacts property campaign",
  "top_k": 10
}
```

That JSON is a schema-valid argument object for the declared `api_search` tool. In the hosted eval,
**280 of 281** mode-A failures ended this way, versus **1 of 4,785** correctly-parsed turns — a clean
parser-side split, not model behaviour.

**Mode B — raw Harmony flattened into `content`.** The server parsed *nothing*; special tokens were
stripped to bare text. Real output:

```
...Need to find API for adding campaign members. Search.
assistantcommentary to=functions.api_search json{"query": "campaign member add", "top_k": 5}
assistantcommentary{"results": [{"id": "salesforce.sobjects.campaignmember.create", ...
```

This is the decisive one. `assistantcommentary to=functions.api_search` is
`<|start|>assistant<|channel|>commentary to=functions.api_search <|constrain|>json<|message|>` with
the special tokens stripped. **The model emitted a textbook-correct Harmony tool call** — right
channel (`commentary`), right recipient (`functions.` prefixed) — and the server failed to decode
it. Note also the trailing `assistantcommentary{"results": ...}`: generation ran *past* `<|call|>`,
so the model went on to hallucinate its own tool result. The `<|call|>` stop token was not honored.

## What we ruled out

The drop is **stochastic and per-call** — not a function of the request. Replaying the *identical*
captured request reproduces it at the same few-percent rate. Empirically eliminated as triggers:
request body/shape, `content: null` vs `""`, echoed `reasoning_content`, tool-result size,
conversation depth, `X-Session-ID`, TCP keep-alive / connection pinning, HTTP client
(urllib / httpx / AsyncOpenAI), and request headers. A local MITM proxy makes no difference
(direct 31.2% vs proxied 31.2%).

That points to something nondeterministic server-side — continuous-batching, a streaming-parser
race, or a subset of workers misconfigured for Harmony. **We can't see your stack, so we're asking
rather than asserting:**

1. What vLLM version serves `openai/gpt-oss-120b`, and with which `--tool-call-parser` /
   `--reasoning-parser` flags?
2. Is that config uniform across every replica in the pool?

(For reference, vLLM PR **#42454** — "Handle real-world gpt-oss tool call output in Harmony parsing",
merged 2026-05-13, first shipped in **v0.22.0** — fixes a related class of bug where tool calls are
classified by *channel* instead of by *recipient*. v0.15.0–v0.21.0 are affected. It may not be this
exact issue, since our failing samples carry a correct `functions.` recipient on the `commentary`
channel, but the version is worth checking.)

---

## Separately: prefix caching returns zero benefit

Six back-to-back requests with a byte-identical 36.9k-token prefix:

| | TTFT |
|---|---|
| floor (547 tok, negligible prefill) | 1.03s |
| cold (36.9k tok, unique every call) | 2.78s |
| warm (36.9k tok, **identical** every call) | **2.85s** ← should be ~1.03s |

`usage.prompt_tokens_details.cached_tokens` reads **0** on every request. Prefill is provably visible
in TTFT (547→1.10s, 18.5k→1.87s, 36.9k→2.72s, 74.3k→4.35s), so a cache hit would show as a 2.75×
collapse. It doesn't. Every turn of every agent rollout re-prefills the entire conversation.

`PrimeIntellect-ai/router` defaults to `policy = PolicyType::RoundRobin` (`src/lib.rs:265`), while the
same repo ships **`CacheAware`** (radix prefix tree, `src/tree.rs`) and **`ConsistentHash`** — which
reads the `x-session-id` header (`src/policies/consistent_hash.rs:317`) that **verifiers already sends
on every request** (`X-Session-ID: <trajectory_id>`). Round-robin discards that affinity key, so turn
N+1 lands on a different worker than turn N and the warm KV cache is always on the wrong node.

`src/metrics.rs:481` describes `cached_prompt_tokens` as "an additive signal the platform can apply a
discount to" — that counter should be ~0 for every agentic run today.

**Ask:** set the routing policy to `cache_aware` or `consistent_hash` for multi-turn/agentic models.

---

## Impact

Any `gpt-oss-120b` benchmark number produced on Prime Inference is unusable. AutomationBench's
published `avg_score` of 0.048 reflects a model whose tool calls were destroyed in ~74% of rollouts,
not a model that failed the tasks.
