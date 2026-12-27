"""Is the repaired session file well-formed under the new pairing checker?"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "tests")
import harness  # noqa: E402

A = harness.A

for name in ("20261227-150131-a249", ):
    payload = json.loads(Path(".agent_sessions", f"{name}.json").read_text())
    fixed, problems = A.repair_transcript(payload["messages"])
    print(f"{name}: {len(payload['messages'])} messages")
    print(f"   pairing problems found: {len(problems)} {problems}")
    print(f"   unchanged: {fixed == payload['messages']}")
    last = payload["messages"][-1]
    print(f"   last message: role={last['role']} "
          f"tool_calls={len(last.get('tool_calls') or [])}")

# and the intact 359-message reference, as a control
ref = json.loads(Path("tool-call-error.json").read_text())
fixed, problems = A.repair_transcript(ref["messages"])
print(f"\ntool-call-error.json: {len(ref['messages'])} messages, "
      f"problems={len(problems)} {problems}")
