# hai-context

The composition's context and cloud lane: the OpenAI-compatible proxy on 18701,
the memory tiers the engine composes, and the escalation fence. The
composition's own rules are in `../CLAUDE.md`; the memoryfield and `hai-memory`
are documented in `README.md`.

- Only `gateway` may escalate to the cloud lane for any purpose; another principal only for what `cloud.PRINCIPAL_PURPOSES` names (`scheduler` → `wrap`). The 403 lives at `escalate()`'s entrance in `src/hai_context/app.py`, never at a call site.
- `escalate()` assembles its own messages from the scroll and forwards role and content only, with no tools and no stream, so no coding agent runs through the metered lane (DECISIONS D.24).
- A coding tier reaches OpenRouter by calling it directly instead, off-box and unmetered (`background/tiers.toml`, DECISIONS D.26); routing an agent through this lane needs a pass-through route, not a change to `escalate()`.
- The caps a call is judged against are `caps_now()` — the dial's `~/.config/hai/cloud-caps.json` over `config.cloud.*`, field by field, per request; a test must point `cloud.CAPS_FILE` at `tmp_path` or it reads the owner's live caps.
- A test that isolates the token file must isolate the token store too: `TOKEN_FILE`/`--token-file` alone leaves `~/.config/hai/tokens/<principal>` answering, and the fail-closed path under test never runs.

- `compact_tools` strips a tool's `parameters` only once the request's own history carries a tool call; nothing re-sends a schema, so a stripped tool's first call is made blind (`toolschemas.py`, `retry.py` forces it anyway as a last resort).

- `identity.py` injects the composed constitution for the audience `x-hai-audience` names; a request with no recognised token is composed for `unknown` whatever it claimed, and the audience is checked against the allowlist before it is joined to a path.
