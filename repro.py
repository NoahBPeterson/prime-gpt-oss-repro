#!/usr/bin/env python3
"""
Minimal reproduction: gpt-oss-120b Harmony tool calls are intermittently dropped.

Sends ONE fixed 10-message tool-using conversation (conversation.json) N times to an
OpenAI-compatible endpoint and counts how often the tool call is lost.

Stdlib only. No verifiers, no eval harness, no sandbox.

  # Prime Inference
  python3 repro.py --base-url https://api.pinference.ai/api/v1 --api-key "$PRIME_API_KEY" -n 200

  # Control (any other gpt-oss-120b provider)
  python3 repro.py --base-url https://openrouter.ai/api/v1 --api-key "$OPENROUTER_API_KEY" -n 200

A healthy endpoint returns a tool call essentially 100% of the time: the conversation ends
on a `tool` message whose content lists API endpoints, and the only sensible next step is
another api_search / api_fetch call.

FAILURE MODES (both = the tool call never reaches the client, so an agent loop dies here):
  A  tool_calls=null, content empty, and the tool ARGUMENTS are stranded at the end of the
     `reasoning` field  ->  e.g. reasoning ends: ...Search.{"query": "...", "top_k": 5}
  B  tool_calls=null, and the RAW harmony transcript is flattened into `content`, e.g.
     'analysis...assistantcommentary to=functions.api_search json{"query": ...}'
     ^ this proves the model emitted a well-formed Harmony tool call on the `commentary`
       channel with a proper `functions.` recipient, and the server failed to decode it.
"""
import argparse, json, os, re, sys, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

HARMONY = re.compile(r'^\s*(analysis|commentary|final)\b|assistantfinal|assistantanalysis'
                     r'|assistantcommentary|commentary\s*to=')
TAIL_JSON = re.compile(r'\{\s*"[a-zA-Z_]+"\s*:.*\}\s*$', re.S)

HERE = os.path.dirname(os.path.abspath(__file__))


def classify(msg):
    """-> ('ok'|'A'|'B'|'prose', evidence)"""
    if msg.get("tool_calls"):
        return "ok", None
    content = msg.get("content") or ""
    # NB: raw OpenAI-compatible APIs use `reasoning`; verifiers renames it to `reasoning_content`.
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    if HARMONY.search(content):
        return "B", content[:220]
    if reasoning.strip() and not content.strip():
        tag = "A" if TAIL_JSON.search(reasoning) else "A"
        return tag, reasoning[-220:]
    return "prose", content[:120]


def call(args, _i):
    body = dict(json.load(open(os.path.join(HERE, "conversation.json"))))
    body["model"] = args.model
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {args.api_key}",
                 "Content-Type": "application/json",
                 # NB: Cloudflare in front of some endpoints 403s the default Python UA.
                 "User-Agent": "curl/8.7.1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return "err", f"HTTP {e.code}: {e.read()[:120].decode('utf-8', 'replace')}"
    except Exception as e:
        return "err", str(e)[:120]
    return classify(d["choices"][0]["message"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key", required=True)
    p.add_argument("--model", default="openai/gpt-oss-120b")
    p.add_argument("-n", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(ex.map(lambda i: call(args, i), range(args.n)))

    counts = {k: 0 for k in ("ok", "A", "B", "prose", "err")}
    evidence = {}
    for k, ev in results:
        counts[k] += 1
        if k in ("A", "B") and k not in evidence:
            evidence[k] = ev

    n = counts["ok"] + counts["A"] + counts["B"] + counts["prose"]
    dropped = counts["A"] + counts["B"]
    print(f"\nendpoint : {args.base_url}")
    print(f"model    : {args.model}")
    print(f"requests : {args.n}  (errors: {counts['err']})\n")
    print(f"  tool call returned OK          : {counts['ok']:>4}")
    print(f"  DROPPED - mode A (args in reasoning) : {counts['A']:>4}")
    print(f"  DROPPED - mode B (raw harmony in content): {counts['B']:>4}")
    print(f"  answered in prose (no tool)    : {counts['prose']:>4}")
    print(f"\n  >>> TOOL-CALL DROP RATE: {dropped}/{n} = {dropped / n * 100:.2f}%" if n else "")
    for k, ev in evidence.items():
        print(f"\n--- evidence, mode {k} ---\n{ev!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
