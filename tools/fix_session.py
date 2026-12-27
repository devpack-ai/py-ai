"""Repair .agent_sessions/20261227-150131-a249.json.

Two problems:

1. JSON syntax. The last assistant message is closed with `},` and is then
   followed by a stray empty object before the `messages` array closes:

       "content": "...this change."
      },

      }
     ],

   -> json.decoder.JSONDecodeError: Expecting value: line 3150 column 3.
   Fix: drop the dangling comma and the empty object.

2. The payload is not what `_session_payload()` writes: `reasonings` and
   `exchanges` are missing, so `_load_session()` restores the transcript only
   and warns that the session "predates reasoning/raw persistence".

   `tool-call-error.json` is the intact final autosave of this very session
   (same id/created/title/updated). Its first 319 messages are identical to
   this file's, so it is a strict superset and can supply the companion
   fields. Alignment is asserted below, not assumed:
     - `reasonings` is 1:1 with assistant messages, and every entry's `turn`
       matches the user-turn its assistant message belongs to;
     - `exchanges` are the raw requests, in order, each carrying the message
       count of the request (system prompt included).
   The truncated file keeps 136 assistant messages out of 151, so the correct
   slices are reasonings[:136] and exchanges[:137] (the 136 successes plus
   the interleaved error exchanges up to the request that produced the last
   retained assistant message).

Written back exactly the way JsonSessionStore.save() does: ensure_ascii=False,
indent=1, atomic .tmp replace. Original kept as <name>.bak.
"""

import importlib.util
import json
import re
from pathlib import Path

SESSION = Path(".agent_sessions/20261227-150131-a249.json")
BACKUP = SESSION.with_suffix(".json.bak")
REFERENCE = Path("tool-call-error.json")

BAD = 'this change."\n  },      \n \n  }\n ],\n'
GOOD = 'this change."\n  }\n ],\n'

raw = SESSION.read_text()
if not BACKUP.exists():
    BACKUP.write_text(raw)

# ---- 1. syntax ------------------------------------------------------------
if BAD in raw:
    raw = raw.replace(BAD, GOOD)
data = json.loads(raw)  # raises rather than writing anything invalid
messages = data["messages"]
print(f"syntax OK: {len(messages)} messages")

# ---- 2. companion fields --------------------------------------------------
ref = json.load(REFERENCE.open())
assert ref["id"] == data["id"], "reference is a different session"
assert ref["messages"][: len(messages)] == messages, \
    "reference transcript is not a superset; refusing to graft"

if "reasonings" not in data or "exchanges" not in data:
    r, e = ref["reasonings"], ref["exchanges"]
    assistant = [m for m in ref["messages"] if m.get("role") == "assistant"]
    assert len(r) == len(assistant), \
        f"reasonings {len(r)} != assistant messages {len(assistant)}"

    # every reasoning must sit on the turn its assistant message is on
    turn, turn_of = 0, []
    for m in ref["messages"]:
        if m.get("role") == "user":
            turn += 1
        if m.get("role") == "assistant":
            turn_of.append(turn)
    assert all(a == x["turn"] for a, x in zip(turn_of, r)), \
        "reasoning turn numbers do not line up with the transcript"

    keep = sum(1 for m in messages if m.get("role") == "assistant")

    # exchanges: count requests up to the one that produced the last kept
    # assistant reply (its request carried len(messages) entries + system)
    def request_size(x):
        m = (x.get("request") or {}).get("messages")
        if isinstance(m, str):
            found = re.match(r"\((\d+) messages omitted", m)
            return int(found.group(1)) if found else None
        return len(m) if isinstance(m, list) else None

    cut = None
    successes = 0
    for index, x in enumerate(e):
        if not x.get("error"):
            successes += 1
        if successes == keep:
            cut = index
            break
    assert cut is not None, "could not locate the final exchange"
    # that request carried the conversation as it stood BEFORE the reply it
    # produced (len(messages) - 1 turns) plus the system prompt:
    #   (len(messages) - 1) + 1 == len(messages)
    assert request_size(e[cut]) == len(messages), (
        f"exchange {cut} carried {request_size(e[cut])} messages, "
        f"expected {len(messages)}")

    data["reasonings"] = r[:keep]
    data["exchanges"] = e[: cut + 1]
    print(f"grafted reasonings[:{keep}] and exchanges[:{cut + 1}]")

# ---- 3. write it the way the store does -----------------------------------
# Re-key into the order _session_payload() produces (id, created, title,
# updated, model, protocol, messages, reasonings, exchanges, skill, plan,
# plan_task) so a later diff against a real save is empty. JSON object order
# is not semantic, but matching it keeps the file indistinguishable from one
# py-ai wrote itself.
CANONICAL = ("id", "created", "title", "updated", "model", "protocol",
             "messages", "reasonings", "exchanges", "skill", "plan",
             "plan_task")
extra = [k for k in data if k not in CANONICAL]
assert not extra, f"unexpected keys in payload: {extra}"
data = {k: data[k] for k in CANONICAL if k in data}

tmp = SESSION.with_suffix(".tmp")
tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
tmp.replace(SESSION)
print(f"wrote {SESSION} ({SESSION.stat().st_size} bytes)")

# ---- 4. verify with py-ai's own loader ------------------------------------
spec = importlib.util.spec_from_file_location("pyai", "py-ai.py")
pyai = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pyai)

store = pyai.JsonSessionStore(".agent_sessions")
print("\nJsonSessionStore.list():")
for s in store.list():
    print("   ", s)
loaded = store.load(data["id"])
assert loaded, "store.load() returned None"
assert loaded == data, "round-trip mismatch"
print(f"\nstore.load('{data['id']}'): OK")
for key in ("title", "updated", "model", "protocol", "skill", "plan",
            "plan_task"):
    print(f"   {key:10s} = {loaded.get(key)!r}")
print(f"   messages   = {len(loaded['messages'])}")
print(f"   reasonings = {len(loaded.get('reasonings', []))}")
print(f"   exchanges  = {len(loaded.get('exchanges', []))}")

# the pieces _load_session() touches, exercised without a live client
conv = loaded["messages"]
assert conv[-1]["role"] == "assistant", conv[-1]["role"]
reasonings = [x if isinstance(x, dict) else {"turn": None, "text": x}
              for x in loaded.get("reasonings", [])]
exchanges = [pyai.exchange_from_saved(x) for x in loaded.get("exchanges", [])]
print(f"   exchange_from_saved(): {len(exchanges)} ok; "
      f"turn_reasonings = {len([x['text'] for x in reasonings])}")
print("\nOK: file is valid JSON and loads through JsonSessionStore")
