#!/usr/bin/env python3
"""Score the rollout-level A/B on PARSER HEALTH (not task score)."""
import glob, json, re, statistics

# NB: verifiers renames the API's `reasoning` field to `reasoning_content`.
HARMONY = re.compile(r'^\s*(analysis|commentary|final)\b|assistantfinal|assistantanalysis'
                     r'|assistantcommentary|commentary\s*to=')


def load(arm):
    rows = []
    for f in glob.glob(f"outputs/{arm}/**/results.jsonl", recursive=True):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def report(arm):
    rows = load(arm)
    if not rows:
        return
    modeA = modeB = 0
    tool_ok = 0
    for r in rows:
        comp = r.get("completion") or []
        tool_ok += sum(1 for m in comp if m.get("tool_calls"))
        if any(HARMONY.search(m.get("content") or "") for m in comp if m.get("role") == "assistant"):
            modeB += 1
        last = comp[-1] if comp else {}
        if (last.get("role") == "assistant" and not last.get("tool_calls")
                and not (last.get("content") or "").strip()
                and (last.get("reasoning_content") or last.get("reasoning") or "").strip()):
            modeA += 1
    n = len(rows)
    corrupted = modeA + modeB
    turns = statistics.median(
        [sum(1 for m in (r.get("completion") or []) if m.get("role") == "assistant") for r in rows])
    reward = statistics.mean([r.get("reward", 0) or 0 for r in rows])
    print(f"{arm:<11}{n:>4}{modeA:>7}{modeB:>7}{corrupted / n * 100:>10.1f}%"
          f"{tool_ok:>8}{turns:>8.0f}{reward:>10.3f}")


print(f"{'arm':<11}{'n':>4}{'modeA':>7}{'modeB':>7}{'corrupted':>11}{'toolcalls':>8}{'med_turns':>8}{'reward':>10}")
for arm in ("prime", "openrouter"):
    report(arm)
print("\nmodeA = tool args stranded in reasoning; modeB = raw harmony flattened into content.")
print("Both mean tool_calls=null -> ToolEnv's `no_tools_called` stop condition ends the rollout.")
