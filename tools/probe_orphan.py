"""Does a hand-trimmed session (cut mid tool-loop) load and then poison the
next request? This is exactly what trimming a session file by hand does."""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "tests")
import harness  # noqa: E402

A = harness.A
tmp = Path(tempfile.mkdtemp()); os.chdir(tmp)
store = A.JsonSessionStore(".agent_sessions")
Path(".agent_sessions").mkdir()

# A transcript cut in the middle of a tool loop: the assistant asked for two
# tools, only one result survived the trim, and the file also opens on an
# orphaned tool result.
Path(".agent_sessions/cut.json").write_text(json.dumps({
    "id": "cut",
    "messages": [
        {"role": "tool", "tool_call_id": "GONE", "content": "orphan result"},
        {"role": "user", "content": "do the thing"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "read_file", "arguments": "{}"}},
            {"id": "c2", "type": "function",
             "function": {"name": "run_bash", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "only one answer"},
    ],
}))

server = harness.FakeServer()
try:
    agent = harness.make_agent(server, store=store)
    with harness.recorded_console(width=120):
        agent._handle_command("/load cut")
    print("loaded:", len(agent.conversation), "messages")

    # now the next turn: what goes on the wire?
    agent.conversation.append({"role": "user", "content": "keep going"})
    agent._begin_user_turn()
    server.push(*harness.answer("ok"))
    with harness.recorded_console():
        agent._native_turn(agent.conversation)
    sent = server.last_request["messages"]
    print("\nsent to the server:")
    for m in sent[1:]:
        calls = [c["id"] for c in m.get("tool_calls") or []]
        print(f"   {m['role']:10s} tool_call_id={m.get('tool_call_id')!s:8s}"
              f" calls={calls}")

    declared, orphans, unanswered = set(), [], []
    for m in sent:
        if m["role"] == "assistant":
            declared |= {c["id"] for c in m.get("tool_calls") or []}
        elif m["role"] == "tool":
            if m.get("tool_call_id") not in declared:
                orphans.append(m.get("tool_call_id"))
    seen = {m.get("tool_call_id") for m in sent if m["role"] == "tool"}
    for m in sent:
        if m["role"] == "assistant":
            unanswered += [c["id"] for c in m.get("tool_calls") or []
                           if c["id"] not in seen]
    print(f"\n   orphaned tool results (no matching call): {orphans}")
    print(f"   unanswered tool_calls (no result):        {unanswered}")
    print("   => llama.cpp's Jinja template and vLLM reject both")
finally:
    server.stop()
