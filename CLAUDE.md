# hai-context

The composition's context and cloud lane: the OpenAI-compatible proxy on 18701,
the memory tiers the engine composes, and the escalation fence. The
composition's own rules are in `../CLAUDE.md`; the memoryfield and `hai-memory`
are documented in `README.md`.

- Only `gateway` may escalate to the cloud lane for any purpose; another principal only for what `cloud.PRINCIPAL_PURPOSES` names (`scheduler` → `wrap`). The 403 lives at `escalate()`'s entrance in `src/hai_context/app.py`, never at a call site.
- `escalate()` forwards role and content only, with no tools and no stream, so no coding agent can run a cloud model through it (DECISIONS D.24).
- A test that isolates the token file must isolate the token store too: `TOKEN_FILE`/`--token-file` alone leaves `~/.config/hai/tokens/<principal>` answering, and the fail-closed path under test never runs.
