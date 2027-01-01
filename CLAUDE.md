# context

The composition's context and cloud lane: the OpenAI-compatible proxy on 18701, the memory tiers the engine composes, and the escalation fence. The composition's own rules are in `../CLAUDE.md`; the memoryfield and `pronis-memory` are documented in `README.md`.

- Only `gateway` may escalate to the cloud lane for any purpose; another principal only for what `cloud.PRINCIPAL_PURPOSES` names (`scheduler` → `wrap`). The 403 lives at `escalate()`'s entrance in `src/context/app.py`, never at a call site.
- `escalate()` assembles its own messages from the scroll and forwards role and content only, with no tools and no stream, so an agent's tool loop never fits through it (DECISIONS D.24).
- An agent reaches a cloud model through `cloud_passthrough` instead: a body naming a `cloud.PASSTHROUGH_MODELS` slug is forwarded whole — tools and stream included — under the caps, the redaction pass, the egress descriptor and the ledger (DECISIONS D.43).
- That lane cannot assert provenance, because the body is not one this proxy assembled; a new cloud socket is classified `metered-no-provenance` in `machine/contracts/test_every_outbound_route_is_fenced.py`, never `fenced`.
- A change that adds, moves or removes an outbound call also runs pronis's `machine/contracts/` tests: only they enumerate the routes, and context's own gate stays green on a stale record.
- `/v1/models` is the engine's 2 s health probe: nothing that waits on the network (a friend's box) joins it; such entries go behind `?shared=only`.
- The caps a call is judged against are `caps_now()` — the dial's `~/.config/pronis/cloud-caps.json` over `config.cloud.*`, field by field, per request; a test must point `cloud.CAPS_FILE` at `tmp_path` or it reads the owner's live caps.
- A test that isolates the token file must isolate the token store too: `TOKEN_FILE`/`--token-file` alone leaves `~/.config/pronis/tokens/<principal>` answering, and the fail-closed path under test never runs.

- `compact_tools` cuts a tool's description to one line only once that tool has itself been called in the request's own history (D.37, amended 2026-10-21 and 2027-01-01); its `parameters` always stay, because a model calls a tool without them with `{}` (only `retry.py`'s last resort drops them). It never touches a pass-through cloud model's request, and runs only past `PRONIS_TOOL_COMPACT_SHARE` of the window, so the prefix llama-server caches holds still between steps (D.112).

- `guest_engines.TOOLS` mirrors the core of engine's `GUEST_TOOLS` (`frontend/src-tauri/src/lib.rs`), which pronis `machine/evals/test_tool_choice_eval.py` pins; change all three together.

- A lane that reaches a model with no agent loop gets no constitution unless it sends `x-pronis-audience`.
- llama-server runs with `LLAMA_ARG_REASONING=off`; `thinking.py` turns thinking on per request for the lanes switched on in `~/.config/pronis/thinking.json` (D.110) and asks once more without it when the reply comes back empty. A lane that needs bare JSON still sends `"chat_template_kwargs": {"enable_thinking": false}` itself, which the switch never overrides.
- `identity.py` injects the composed constitution for the audience `x-pronis-audience` names and the kind `x-pronis-kind` names (`personas/<audience>/<kind>/`, D.84); a request with no recognised token is composed for `unknown` whatever it claimed, and the audience is checked against the allowlist before it is joined to a path.
- `memory/sections.py` restates `machine/alignment/compose.py`'s tag-heading parser; change both together, `tests/test_sections.py` fails on any difference between them.
