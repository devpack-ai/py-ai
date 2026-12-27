---
name: change_settings
description: Use when adding, changing, renaming or removing a setting, CLI flag, slash command, or default value in the py-ai project. Covers the layers a setting passes through (argparse -> Agent -> wire -> UI), the consistency tests that fail when a layer is skipped, how a limit must be explained (the value on the wire, not the user's preference), and the traps that have caused real bugs.
---

# Changing a setting in py-ai

Everything lives in the single file `py-ai.py`. A setting is not one value: it
passes through several layers (CLI -> Agent -> wire -> UI), and the suite fails
when they drift apart. Grep for the anchor symbol; this document quotes no line
numbers on purpose, and the row count below is not a claim to keep in sync -
add a row when a setting touches a new place.

| Layer | Anchor to grep | What it is |
|---|---|---|
| CLI declaration | `parser.add_argument("--my-flag"` | the flag, its `type`, `default`, `help` |
| Cross-field validation | `args = parser.parse_args()` | bounds checks live just after this |
| Agent parameter | `class Agent:` + `def __init__` | `my_flag: int = 0,` keyword default |
| Agent state | `self.my_flag = my_flag` | the live value |
| Bridge to CLI | `Agent(` call in `main()` | `my_flag=args.my_flag` |
| Wire | `def _build_payload` | the ONE payload choke point for both transports |
| Wire, per-request decisions | `def _ceiling` | the ONE place a ceiling is chosen for the wire |
| One-shot calls | `client.stream_chat` (grep it) | direct calls that skip the recovery layer |
| UI (rich + Textual) | `def config_entries` | `/config` rows, shared with the Settings tab |
| Sampling UI | `def request_overrides`, `def sampler_rows` | `/settings` only |
| Docs | `README.md` | slash-command table + flag table |

## The invariant that matters most

`/config` answers "what is this run actually doing" and `request_overrides()`
answers "what is on the wire". Both must be **wire-truthful**: a field that is
not sent must never be presented as sent, and when the server supplies the
effective value, show that value instead of a vague placeholder. Every mistake
recorded in this file is a UI that lied about what was sent.

## Changing a default value

1. Change `default=` in `parser.add_argument` **and** the `Agent.__init__`
   keyword default. These are two independent copies, both reachable: tests
   construct `Agent` directly and never touch argparse.
2. Update the `help=` text and the README flag table.
3. Re-check bounds validation in both places: `parser.error(...)` after
   `parse_args()`, and the slash command's own guard.
4. Re-check every `min()`/`max()` that consumes the value - see the zero trap.
5. Decide how "off" renders in `/config` and `/settings`.
6. Run the suite. The flag-coverage test is the one that usually bites.

## Adding a flag

1. `parser.add_argument("--my-flag", type=int, default=0, metavar="N", help=...)`.
   Give it `metavar` or `--help` prints the ugly uppercase form of the name.
2. Add the `Agent.__init__` parameter, `self.my_flag = my_flag`, and
   `my_flag=args.my_flag` at the `Agent(...)` call in `main()`.
3. **Add a `/config` row** or the coverage test fails (see below).
4. Sampling parameters also want a `SAMPLER_DESCRIPTIONS` entry so `/settings`
   can explain them. To read one from the llama.cpp props endpoint, add it to
   `SAMPLER_KEY_ORDER`; to suppress it, `SAMPLER_SKIP_KEYS`.
5. Document it in README (prose and both tables).
6. Test that the value **reaches the wire**, not just the parser:
   `assert server.last_request["my_field"] == ...`. A flag can parse perfectly
   and never be sent.

### The flag-coverage rule (`test_config_covers_every_meaningful_flag`)

It scrapes flags with a regex and requires each to be *mentioned* somewhere in
`config_entries`:

```python
flags = re.findall(r'parser\.add_argument\(\s*\n?\s*"(--[a-z0-9-]+)"', source)
mentioned = flag in haystack or flag.lstrip("-").replace("-", " ") in haystack
```

`haystack` is the row labels plus descriptions. A new flag passes by any one of:

- a row label that de-hyphenates to the flag name;
- the flag written **verbatim** in a description - the `max_turn_requests` row
  satisfies its dashed counterpart this way;
- the test's `exempt` set, **with a comment giving the reason** (that is where
  hidden, aliased and folded rows live).

Two blind spots of that regex - do not rely on it alone:

- it matches only `parser.add_argument`, so a flag declared on a **group**
  (`dry.add_argument("--dry-multiplier", ...)`) is invisible to it;
- its character class excludes underscores, so an **underscore** in a flag
  name is invisible.

Both mean a genuinely undocumented flag can pass the test. Check by hand.

## Adding a slash command

Three places, all enforced by `test_help_covers_every_dispatched_command`:

1. the dispatch chain in `_handle_command`,
2. `SLASH_COMMANDS` (tab completion),
3. `HELP_ENTRIES` (the `/help` listing).

The test AST-scans `_handle_command` for every `"/literal"` and asserts
dispatched == in `/help` == in `SLASH_COMMANDS`, **in both directions**. Adding
to one alone breaks the build.

Traps in the dispatcher:

- **`command` is lower-cased for verb matching; `raw` preserves what the user
  typed.** Slice arguments from `raw`, never from `command` - slicing the
  lower-cased string corrupts model names, paths, JSON and personas.
- **Longest prefix first.** The chain is `startswith`, so the longer command
  must be tested before the shorter one it begins with.
- **A dispatch literal must never contain a space.** A label copied from
  `HELP_ENTRIES` into a dispatch tuple silently killed one command once; a test
  now asserts no dispatch literal contains a space.
- A bare unknown `/word` is reported as a typo, while a message that merely
  starts with a slash (a path) must still reach the model. Do not widen the
  fallback.

`raw[N:]` offsets are hand-counted from the command length and are a standing
typo magnet. After editing, verify that a one-character argument reaches the
handler with exactly one leading space.

## Removing a setting

The removal order that leaves nothing dangling:

1. `HELP_ENTRIES`, `SLASH_COMMANDS`, the dispatch branch (otherwise the
   both-directions test fails on a stale entry).
2. The `config_entries` row and any `request_overrides` entry.
3. The `Agent.__init__` parameter, `self.x`, the `Agent(...)` call, the
   `parser.add_argument`, and any bounds guard.
4. `SAMPLER_DESCRIPTIONS` / `SAMPLER_KEY_ORDER` if it was a sampler param.
5. README prose and both tables.
6. Tests referencing it - including `exempt` entries and the stub agent in
   `tests/harness.py` (`make_stub_agent` defines the attributes
   `config_entries` is called on; drop the attribute there too).

## The wire layer

`_build_payload` is the single choke point for both transports, so a rule about
what goes on the wire belongs there once, not in each transport. It freezes
`self.last_request` via a JSON round-trip (the caller mutates `messages`
afterwards) and `/raw` shows that snapshot - so whatever `_build_payload`
produces is what the UI claims was sent. Keep the two honest together.

`SdkChatClient` needs a second edit for anything it passes as a named argument:
use `openai.NOT_GIVEN` for "absent", never `None`, because the SDK serializes an
explicit `None` as a JSON null and strict servers reject it.

## The zero trap

A default of `0` meaning "no limit" is a **third state**, distinct from both a
real number and `None`. Two failure modes, both hit for real:

- `min(cap or self.max_tokens, self.max_tokens)` collapses *every* request to
  `0` when the user asks for no limit, silently destroying the small internal
  caps. Factor the decision into one helper (`_ceiling`) that returns `None`
  for "omit the field" and lets a per-call cap stand on its own.
- Sending a literal `0` is not the same as omitting the field: most servers
  read it as "generate nothing" or reject the request. Omit it instead:
  `if max_tokens and max_tokens > 0: payload["max_tokens"] = max_tokens`.

Related: keep `0`, `-1` and "unknown" distinguishable in the UI. The llama.cpp
unbounded value means "no limit of mine, fill the context", which is not the
same as "the endpoint told me nothing" - they call for different advice, and
the truncation notice branches on exactly that.

## The preference is not the wire value

The most expensive bug in this family: a message that explains a limit by
reading the **preference** (`self.max_tokens`) when the request carried a
**different number**. The two diverge whenever an internal cap is in play, so
the advice names a knob that cannot fix the problem - and the user has already
raised it, which is why the report arrives as "this should not happen in my
conditions".

The three numbers must be kept separate and passed around together:

| Name | Meaning | Source |
|---|---|---|
| `ceiling` | what goes on the wire | `_ceiling(cap, room=...)` |
| `wanted` | the ceiling before the window clamped it | `_ceiling(cap)` |
| `room` | what the window can still pay for | `_request_room(est_prompt)` |

Route every `finish_reason == "length"` through **one** function
(`_warn_length_finish`) that takes all three plus a `cap_label`, so each cause
is stated by the value that caused it:

| Cause | Advice that works |
|---|---|
| our internal cap (`cap_label`) | nothing - it is deliberate and bounded |
| the window clamped a ceiling (`ceiling < wanted`) | `/compact`; raising `/max-tokens` cannot help |
| the user's ceiling | raise `/max-tokens` |
| no ceiling sent | the server's default, or the window when `n_predict = -1` |

Two corollaries:

- **`_ceiling()` only ever clamps downward.** A caller that passes a hard-coded
  `max_tokens_cap` makes `/max-tokens` a no-op for that request, so any advice
  telling the user to raise it is unreachable. When the request *is* the user's
  answer (the forced-final turn), pass `user_ceiling or DEFAULT` rather than a
  bare constant.
- **`record=False` silences the notice entirely**, which is right for a critique
  and wrong for a summary: a half-written summary silently becomes the
  conversation's memory for every later turn. Label such calls with
  `cap_label="summary"` so a truncation still speaks up without touching the
  accounting.

### Requests that skip the recovery layer

`_stream_with_recovery` is not the only caller. Grep `client.stream_chat` for
the one-shot calls (risk probe, plan generation, critique) that historically
passed a bare integer and so bypassed `_ceiling()` - a user ceiling was silently
ignored there, and `finish_reason` was never examined, so a truncated plan
became truncated JSON and a silently short plan. **All of them now route through
`_ceiling()`; keep it that way.** A new direct call must compute its cap with
`self._ceiling(CAP, room=self._payload_room(payload))`, never pass `CAP` raw.

These calls still differ from a turn in one legitimate way: whether a truncation
is *worth telling the user about*. A cut-off plan warns (the JSON is corrupted);
a critique hitting its small bound only logs, because `/verify` must not nag.
Decide that per call - it is a judgment, not an accident.

### Estimating a prompt

`estimate_tokens(json.dumps(messages))` **under-counts**: the native tool
schemas ride in the request body but live outside `messages` (~1.8k tokens).
Add them when the estimate gates anything real. And when a retry loop mutates
`messages` between attempts (overflow shrinks the largest tool result, a
collapse appends a nudge), measure **inside** the loop - a figure computed once
clamps the retry to the wrong room. Hoist only the per-request-constant part
(the schema dump) out of it.

### Destructive recovery needs a conservative matcher

`is_context_overflow` gates a recovery that **silently truncates the largest
tool result**. A false positive therefore destroys data over a problem the
server never reported, while a miss costs one clear error. Keep the matcher
biased that way: specific codes and set phrases match alone, weak words
(`exceed`, `overflow`) only count next to the word "context". Never widen it to
`"context" in body and "length" in body`.

## Reflecting a server value

When the agent does not set a value, the effective number may still be
knowable: `probe_sampler_settings()` reads the props endpoint at startup into
`self.server_settings`. Resolve it rather than printing a bare "server
default", and keep three states distinct in text:

| Shown | Meaning |
|---|---|
| `server default: 2048` | published, and this is it |
| `server default: unbounded (fills the context window)` | the server sets no output limit |
| `server default (not published by the endpoint)` | vLLM and hosted APIs; genuinely unknown |

Put our override on the **server's row** (`n_predict`) rather than as a
disconnected second parameter - `sampler_rows` does this so `/settings` and the
Textual tab cannot disagree.

## Keeping the two UIs identical

`/config` rows come from `config_entries`, which the Textual Settings tab also
calls - so display logic there must be a **module-level function**, not an
`Agent` method: `config_entries` is invoked on stub and bare objects that only
borrow it (`A.Agent.config_entries(Bare())`), and a `self._helper()` call
raises `AttributeError` there. Use `getattr(self, "server_settings", None)` for
the same reason.

`/settings` rows come from `sampler_rows(server_settings, overrides)`, shared by
the rich renderer and `_populate_settings_inner`. Edit that once.

## Tests

```
python3 tests/run_all.py            # full suite, about 5 min, per-module subprocesses
python3 tests/test_features.py      # config / help / skills / stats surface
python3 tests/test_cli_extra.py     # flags reaching the wire (subprocess CLI)
python3 tests/audit_coverage.py     # API surface with no test reference at all
```

Harness notes:

- `FakeServer` records every request body: `server.last_request["field"]`.
  Assert absence with `assert "field" not in server.last_request`.
- `make_agent(server, max_tokens=...)` builds an `Agent` with test defaults and
  bypasses argparse, so argparse defaults are only covered by the subprocess
  tests in `test_cli_extra.py` and `test_registry_cli.py`, which launch the
  program with `run_cli(server, "--flag", "v")`.
- `recorded_console()` captures printed output; call the returned getter once,
  because rich's export clears the buffer.
- **Notices wrap at the console width.** A substring assertion across a long
  message fails for reasons that have nothing to do with the code. Normalize
  first: `text = " ".join(output().split())`. Do this for the *negative*
  assertions too - it is what makes them strict, since a line break would
  otherwise let a forbidden phrase slip through.
- A subprocess CLI test needs real input: a bare newline as stdin produces no
  user message, so no request is made and `server.last_request` is empty. Pass
  `message="hi\n"` and push an answer for it.
- Assert the **wire** value, not just the preference:
  `server.last_request["max_tokens"]`. A fix that only changes what the agent
  believes still sends the old number.
- Each test runs in a fresh temp working directory, so relative paths such as
  `.agent_skills` and `.agent_sessions` neither leak between tests nor touch
  this repository while the suite runs.
- `make_stub_agent()` and the `Bare` class inside `test_features.py` are
  minimal objects that borrow `config_entries`. A new row reading a new
  attribute breaks them unless the attribute is added there too, or the row
  reads it through `getattr`.

## Checklist before calling it done

- [ ] argparse default **and** `Agent.__init__` default both changed
- [ ] the `Agent(...)` call in `main()` passes it
- [ ] a `/config` row exists, or an `exempt` entry carrying a reason
- [ ] slash command added in all three places, longest prefix first, arguments
      sliced from `raw`
- [ ] wire truth: what `/settings` claims matches what `_build_payload` builds
- [ ] no `min()`/`max()` silently swallows the new off value
- [ ] every request that sends the value goes through the one helper - grep the
      raw call sites (`client.stream_chat`, `_build_payload`) and confirm none
      passes a bare constant
- [ ] a message that explains a limit reads the **wire value**, not the
      preference, and the advice it gives can actually be followed
- [ ] prompt estimates include what rides outside `messages`, and are measured
      inside any loop that mutates the payload
- [ ] README prose, the slash-command table and the flag table
- [ ] one test for the value on the wire, one for the off/zero state
- [ ] full suite green, and the failure count compared against the baseline
      recorded **before** the change: a pre-existing failure is not yours to
      fix, and an unrecorded baseline costs a debugging detour

## Traps at a glance

| Trap | Consequence |
|---|---|
| Two copies of the default (argparse and `Agent.__init__`) | one path keeps the old value silently |
| Flag added, no `/config` row | the flag-coverage test fails |
| Underscore in a flag name, or declared on a group | invisible to the coverage regex; passes untested |
| Command added in one of the three places | the help/completion both-directions test fails |
| Argument sliced from the lower-cased `command` | corrupts case-sensitive arguments |
| `startswith` order wrong | the shorter command swallows the longer one |
| A space inside a dispatch literal | the command stops working entirely |
| `min(cap or x, x)` where `x` can be the off value | every request collapses to that value |
| A notice that reads the preference, not the wire value | advice pointing at a knob that cannot fix it |
| A hard-coded `max_tokens_cap` on a request that is the user's answer | `/max-tokens` silently ignored; the notice lies |
| A one-shot `client.stream_chat` with a bare integer | bypasses `_ceiling()`; user ceiling ignored, truncation unseen |
| `record=False` on a call whose truncation corrupts history | a half-written summary becomes the memory, silently |
| Prompt estimate from `messages` alone | forgets the tool schemas (~1.8k); room is over-estimated |
| Prompt estimate computed once, outside a retry loop | clamps the retry to the pre-shrink room |
| A clamp that can raise a ceiling (`max(min(...), floor)`) | exceeds the limit the user asked for |
| Catch-all `except:` around an interactive retry | `int(None)` at EOF spins forever; never starts on a piped stdin |
| Two thresholds for one rule (guard at 1.0x, advice at 0.75x) | a value passes the check that guarantees a full window |
| Widening `is_context_overflow` | silent truncation of the largest tool result over a non-overflow 400 |
| The off value sent literally instead of omitted | the server generates nothing, or rejects the request |
| `None` where the SDK wants `openai.NOT_GIVEN` | a JSON null on the wire, rejected |
| `self._helper()` called from `config_entries` | `AttributeError` on stub and bare agents |
| Editing only the rich renderer | the Textual Settings tab disagrees |
| `metavar` omitted | `--help` prints the ugly uppercase form |
