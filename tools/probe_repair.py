"""repair_transcript() against awkward but realistic shapes."""

import sys
sys.path.insert(0, "tests")
import harness  # noqa: E402

A = harness.A


def call(cid, name="read_file"):
    return {"role": "assistant", "content": "working",
            "tool_calls": [{"id": cid, "type": "function",
                            "function": {"name": name, "arguments": "{}"}}]}


def res(cid):
    return {"role": "tool", "tool_call_id": cid, "content": "r"}


def shape(msgs):
    out = []
    for m in msgs:
        if m["role"] == "tool":
            out.append(f"res:{m['tool_call_id']}")
        elif m.get("tool_calls"):
            out.append("asst:" + ",".join(c["id"] for c in m["tool_calls"]))
        else:
            out.append(m["role"])
    return " ".join(out)


def check(label, msgs, expect):
    fixed, problems = A.repair_transcript(msgs)
    got = shape(fixed)
    ok = got == expect
    # invariants: no orphan, no duplicate id, no unanswered call
    declared, seen = set(), []
    bad = []
    for m in fixed:
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                if c["id"] in declared:
                    bad.append(f"duplicate call {c['id']}")
                declared.add(c["id"])
        elif m["role"] == "tool":
            cid = m["tool_call_id"]
            if cid not in declared:
                bad.append(f"orphan {cid}")
            if cid in seen:
                bad.append(f"double result {cid}")
            seen.append(cid)
    bad += [f"unanswered {c}" for c in declared if c not in seen]
    print(f"[{'PASS' if ok and not bad else 'FAIL'}] {label}")
    print(f"        got      {got}")
    if not ok:
        print(f"        expected {expect}")
    if bad:
        print(f"        INVARIANT VIOLATIONS: {bad}")
    if problems:
        print(f"        problems: {problems}")
    return ok and not bad


results = []
U = {"role": "user", "content": "q"}

results.append(check("clean transcript is untouched",
                     [U, call("a"), res("a"), U],
                     "user asst:a res:a user"))

results.append(check("orphan result dropped",
                     [res("X"), U],
                     "user"))

results.append(check("unanswered call at end gets a placeholder",
                     [U, call("a")],
                     "user asst:a res:a"))

results.append(check("two calls, one result",
                     [{"role": "assistant", "content": "x", "tool_calls": [
                         {"id": "a", "type": "function",
                          "function": {"name": "f", "arguments": "{}"}},
                         {"id": "b", "type": "function",
                          "function": {"name": "g", "arguments": "{}"}}]},
                      res("a"), U],
                     "asst:a,b res:a res:b user"))

results.append(check("duplicate result dropped",
                     [U, call("a"), res("a"), res("a"), U],
                     "user asst:a res:a user"))

results.append(check("result filed after a later user turn",
                     [U, call("a"), U, res("a"), U],
                     "user asst:a res:a user user"))

results.append(check("multi-turn, cut in the middle of each",
                     [U, call("a"), res("a"), U, call("b"), call("c"), U],
                     "user asst:a res:a user asst:b res:b asst:c res:c user"))

results.append(check("text protocol (no tool roles at all) untouched",
                     [U, {"role": "assistant", "content": "hi"}, U],
                     "user assistant user"))

results.append(check("empty transcript", [], ""))

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
