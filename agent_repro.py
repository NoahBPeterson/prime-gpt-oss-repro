#!/usr/bin/env python3
"""
Multi-turn reproduction: a dropped tool call KILLS the whole agent rollout.

`repro.py` measures the per-CALL drop rate (~4-8%). That sounds survivable. It isn't:
an agent rollout is a chain of ~14 tool calls, and ONE drop ends it. This script runs
the actual loop and reports how many ROLLOUTS die.

Self-contained: stdlib only. The three tools are simulated in-process (canned but
realistic API-catalog responses), so there is no sandbox, no eval harness, and no
dependency on any environment package. We are measuring the INFERENCE ENDPOINT, not
the task -- so a fake tool backend is exactly right.

The agent loop mirrors verifiers' ToolEnv:
  - model returns tool_calls  -> execute them, append results, continue
  - model returns no tool_calls -> STOP (this is verifiers' `no_tools_called` condition)

A rollout is KILLED if it stops because the tool call was DROPPED by the server:
  mode A: tool_calls=null, content empty, args stranded at the end of `reasoning`
  mode B: tool_calls=null, raw harmony flattened into `content`
A rollout FINISHES cleanly if the model deliberately stops and writes a final answer.

  python3 agent_repro.py --base-url https://api.pinference.ai/api/v1 --api-key "$PRIME_API_KEY"   -r 30
  python3 agent_repro.py --base-url https://openrouter.ai/api/v1    --api-key "$OPENROUTER_API_KEY" -r 30
"""
import argparse, base64, json, os, re, sys, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor

HARMONY = re.compile(r'^\s*(analysis|commentary|final)\b|assistantfinal|assistantanalysis'
                     r'|assistantcommentary|commentary\s*to=')

TOOLS = [
    {"type": "function", "function": {
        "name": "api_search",
        "description": "Search the catalog of available SaaS API endpoints.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "top_k": {"type": "integer"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "api_fetch",
        "description": "Call a SaaS API endpoint.",
        "parameters": {"type": "object", "properties": {
            "method": {"type": "string"}, "url": {"type": "string"},
            "params": {"type": "object"}, "body": {"type": "object"}}, "required": ["method", "url"]}}},
    {"type": "function", "function": {
        "name": "base64_encode",
        "description": "Base64-encode a string.",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}},
                       "required": ["text"]}}},
]

CATALOG = [
    {"id": "salesforce.sobjects.contact.query", "method": "GET",
     "url": "https://api.salesforce.com/services/data/v61.0/query",
     "description": "Query Contact records with SOQL. Filter by Title, Email, AccountId."},
    {"id": "salesforce.sobjects.campaignmember.create", "method": "POST",
     "url": "https://api.salesforce.com/services/data/v61.0/sobjects/CampaignMember",
     "description": "Add a Contact or Lead to a Campaign. Requires CampaignId and ContactId."},
    {"id": "salesforce.sobjects.contact.update", "method": "PATCH",
     "url": "https://api.salesforce.com/services/data/v61.0/sobjects/Contact/{id}",
     "description": "Update fields on an existing Contact record."},
    {"id": "gmail.messages.send", "method": "POST",
     "url": "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
     "description": "Send an email. Body must be a base64url-encoded RFC 2822 message."},
    {"id": "slack.chat.postMessage", "method": "POST",
     "url": "https://slack.com/api/chat.postMessage",
     "description": "Post a message to a Slack channel."},
]

TASK = ("Add all Director-level contacts at Hendricks Manufacturing to the Q2 Executive Outreach "
        "campaign (ID: 701xx000001EXE1), then post a summary to the #campaigns Slack channel. "
        "Follow the standard enrollment guidelines.")
SYSTEM = ("You are a workflow automation agent. Execute the requested task using the available "
          "tools. Do not ask clarifying questions - use the information provided. Search for the "
          "endpoints you need, then call them. When the task is complete, reply with a summary.")


def fat_catalog(n_entries):
    """AutomationBench's api_search returns a 3-5KB endpoint catalog. Match that."""
    out = []
    for i in range(n_entries):
        base = CATALOG[i % len(CATALOG)]
        e = dict(base)
        e["id"] = f"{base['id']}.v{i}"
        e["description"] = (base["description"] + " Requires OAuth2 scopes; rate limited to 100 "
                            "req/min. Returns the created record id and audit metadata. "
                            "Validate field-level permissions before mutating.")
        e["params"] = {"fields": ["Id", "Name", "Title", "Email", "AccountId", "OwnerId"],
                       "auth": "oauth2", "version": "v61.0"}
        out.append(e)
    return out


def run_tool(name, args, result_entries):
    """Simulated tool backend. Deterministic, realistic shapes/sizes."""
    if name == "api_search":
        return json.dumps({"results": fat_catalog(result_entries)})
    if name == "api_fetch":
        url = args.get("url", "")
        if "query" in url:
            return json.dumps({"records": [
                {"Id": "003xx000004MNO1", "Name": "Priya Shah", "Title": "Director of Operations",
                 "Email": "p.shah@hendricks.example.com"},
                {"Id": "003xx000004MNO3", "Name": "Marcus Wong", "Title": "Director of Finance",
                 "Email": "m.wong@hendricks.example.com"}]})
        return json.dumps({"success": True, "id": "a0Bxx0000012345", "status": "created"})
    if name == "base64_encode":
        return json.dumps({"encoded": base64.b64encode(
            str(args.get("text", "")).encode()).decode()})
    return json.dumps({"error": f"unknown tool {name}"})


def post(args, messages):
    body = {"model": args.model, "messages": messages, "tools": TOOLS}
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json",
                 "User-Agent": "curl/8.7.1"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]


def seed_messages(args):
    """Start the rollout from a REAL mid-rollout state.

    A from-scratch synthetic conversation under-reproduces the bug (the model solves the toy
    task in ~5 calls, and the drop rate on that short/clean context is ~0.6%). conversation.json
    is a real AutomationBench conversation captured verbatim -- an agent 4 tool calls deep,
    still hunting for the right endpoint. That is the state real rollouts spend most of their
    time in, and it drops tool calls at ~4.5%. We seed there and let the agent continue.

    Use --from-scratch to run the synthetic task instead and see the difference for yourself.
    """
    if args.from_scratch:
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": TASK}]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "conversation.json")) as f:
        return list(json.load(f)["messages"])


def rollout(args, i):
    """Returns (outcome, n_tool_calls). outcome in {KILLED_A, KILLED_B, finished, max_turns, err}"""
    messages = seed_messages(args)
    calls = 0
    for _turn in range(args.max_turns):
        try:
            m = post(args, messages)
        except Exception as e:
            return "err", calls

        tool_calls = m.get("tool_calls")
        content = m.get("content") or ""
        # NB: raw OpenAI-compatible APIs name this `reasoning`; verifiers renames it `reasoning_content`.
        reasoning = m.get("reasoning") or m.get("reasoning_content") or ""

        if tool_calls:
            calls += len(tool_calls)
            messages.append({"role": "assistant", "content": m.get("content"),
                             "tool_calls": tool_calls})
            for tc in tool_calls:
                fn = tc["function"]
                try:
                    a = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    a = {}
                messages.append({"role": "tool", "tool_call_id": tc["id"],
                                 "content": run_tool(fn["name"], a, args.result_entries)})
            continue

        # No tool calls -> the rollout stops here (verifiers' `no_tools_called`).
        # Was it a DROP, or a deliberate finish?
        if HARMONY.search(content):
            return "KILLED_B", calls
        if reasoning.strip() and not content.strip():
            return "KILLED_A", calls
        return "finished", calls

    return "max_turns", calls


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key", required=True)
    p.add_argument("--model", default="openai/gpt-oss-120b")
    p.add_argument("-r", "--rollouts", type=int, default=30)
    p.add_argument("--max-turns", type=int, default=16)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--from-scratch", action="store_true",
                   help="run the synthetic task from turn 1 instead of seeding from the real "
                        "captured mid-rollout state (under-reproduces; see seed_messages docstring)")
    p.add_argument("--result-entries", type=int, default=14,
                   help="entries in each simulated api_search result (controls tool-result size; "
                        "AutomationBench returns ~3-5KB, which is ~14)")
    args = p.parse_args()

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        res = list(ex.map(lambda i: rollout(args, i), range(args.rollouts)))

    outcomes = [o for o, _ in res]
    calls = sum(c for _, c in res)
    killed = sum(1 for o in outcomes if o.startswith("KILLED"))
    kA = outcomes.count("KILLED_A")
    kB = outcomes.count("KILLED_B")
    fin = outcomes.count("finished")
    mx = outcomes.count("max_turns")
    err = outcomes.count("err")
    n = args.rollouts - err

    print(f"\nendpoint : {args.base_url}")
    print(f"model    : {args.model}")
    print(f"rollouts : {args.rollouts}  (max {args.max_turns} turns each; errors: {err})\n")
    print(f"  KILLED by a dropped tool call : {killed:>3}   (mode A: {kA}, mode B: {kB})")
    print(f"  finished the task normally    : {fin:>3}")
    print(f"  hit the turn limit            : {mx:>3}")
    print(f"\n  tool calls executed OK        : {calls}")
    if n:
        print(f"\n  >>> ROLLOUTS DESTROYED: {killed}/{n} = {killed / n * 100:.1f}%")
        denom = calls + killed
        if denom:
            print(f"  >>> per-call drop rate: {killed}/{denom} = {killed / denom * 100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
