# hai-context — ARCHITECTURE

## What it owns

Everything between the core and the model: the window. It is an
OpenAI-compatible recording proxy on `:18701` that keeps every turn verbatim,
evicts reversibly, applies one policy table, meters tokens, fences egress, and
carries the cloud escalation lane.

Callers do their own work: a core integrates by pointing its engine `base_url`
here and nothing else. This repo never reaches into the core, and never decides
*whether* to escalate — it is the transport for a verdict `hai-research` owns.

## Contract

- Spec: OpenAI `/v1`; Spec 2 rule 5 (shared local token); Spec 4 rule 2 (egress
  fence).
- Port: `127.0.0.1:18701`. `HAI_CONTEXT_HOST` / `HAI_CONTEXT_PORT` move it.
- Auth: the shared local token, read from `HAI_TOKEN_FILE`, never a flag.
  Accepted as `Authorization: Bearer`, `api-key`, `x-api-key` or `x-hai-token`;
  anything else is 401. The token stops here, is never forwarded, and the
  transcript records it as `<redacted>`.
- The guest door, a second listener in the same process on `127.0.0.1:18710`
  (`HAI_GUEST_PORT`), lends the local model to the people named in
  `~/.config/hai/sharing.json` (`HAI_SHARING_FILE`). It answers `GET /v1/models`
  and `POST /v1/chat/completions` only, names a guest by the
  `Tailscale-User-Login` header `tailscale serve` adds (no header is 401, an
  unlisted login 403, sharing off 503, a spent daily cap 429), rebuilds the body
  from an allowlist, and stores only token counts (`guest_usage`). Guests wait
  while an owner request to the local model is in flight; with `policy: stop` an
  owner request cuts a running guest answer.

## How it enters OpenJarvis

Two ways, one live:

- The engine's `[engine.llamacpp] host = "http://127.0.0.1:18701"` — the whole
  proxy integration, no upstream edit.
- `hai_context.memory.plugin`, named in `[plugins] modules`, registers
  anneal-memory under `MemoryRegistry` key `anneal` and the agent's own pages
  under `memoryfield`, and a composite over both plus the engine's own sqlite
  documents tier under `hai`. Only the composite is ever built by the engine:
  every instantiation site reads one value, `[memory] default_backend`, so
  `default_backend = "hai"` is what turns the other tiers on. The store is
  whichever one `HAI_ANNEAL_MCP_COMMAND` names — required, never guessed
  (`DECISIONS.md` D.9, closed 2026-09-08).

## Seams

| seam | direction | contract |
| --- | --- | --- |
| core → proxy | in | OpenAI `/v1/chat/completions`, streaming. A fake must send the token and accept chunked SSE. |
| proxy → upstream | out | `HAI_CONTEXT_UPSTREAM` (llama-server on `:18703`, ollama, or the cloud lane). A fake must stream chunks back and may raise a context-length error, which `retry.py` answers with exactly one compacted retry. |
| scroll store | out | SQLite + FTS5 at `HAI_CONTEXT_DB`. Rows are never rewritten or deleted — eviction is a span headline, so it is reversible by construction. |
| egress fence | out | `egress.py`, both halves of Spec 4 rule 2. Nothing leaves unannounced. |
| `MemoryRegistry` | out | `memory/anneal_backend.py` under key `anneal`; the registry's register+create shape, asserted by `hai-os/machine/contracts/`. |
| event stream | out | `events.py` — what the proxy is doing while it does it. |

## Modules

| path | what it is |
| --- | --- |
| `src/hai_context/app.py` | the proxy: authenticate, forward, stream through, record verbatim |
| `src/hai_context/auth.py` | shared-local-token check (Spec 2 rule 5) |
| `src/hai_context/config.py` | runtime configuration, all of it from the environment or one secret file |
| `src/hai_context/store.py` | verbatim transcript store — request and response bytes as they crossed the port |
| `src/hai_context/scroll.py` | the scroll: every turn in SQLite FTS5, evicted by sequence span |
| `src/hai_context/policy.py` | the policy table — pinned sections, evict order, when headlines fold |
| `src/hai_context/refine.py` | optional condensation of an evicted span, layered on the scroll |
| `src/hai_context/window.py` | the upstream's real context window, and where each number came from |
| `src/hai_context/tokens.py` | token counts, and their provenance |
| `src/hai_context/tokenjuice.py` | a tool output over the size floor is stashed verbatim under its own handle |
| `src/hai_context/artifacts.py` | a tool result over a configurable size lives outside the window |
| `src/hai_context/toolschemas.py` | progressive tool schema loading — tools group into skills by name |
| `src/hai_context/instructions.py` | instruction-block detail tiering |
| `src/hai_context/modeltier.py` | which detail tier a model gets, from arithmetic over its own spec |
| `src/hai_context/concepts.py` | concept composition, a fourth outbound rewrite |
| `src/hai_context/slots.py` | llama.cpp KV-slot control (`POST /slots/{id}?action=save\|restore`) |
| `src/hai_context/retry.py` | one compacted retry on an upstream context-length error |
| `src/hai_context/cloud.py` | the cloud escalation lane — OpenRouter as one more configured upstream |
| `src/hai_context/ledger.py` | every cloud call logged as an exception, with its budget |
| `src/hai_context/egress.py` | the egress fence, in Spec 4 rule 2's two halves |
| `src/hai_context/events.py` | the local event stream |
| `src/hai_context/guests.py` | the guest door: sharing settings, the owner-first gate, per-guest token counts |
| `src/hai_context/memory/anneal_backend.py` | anneal-memory as a `MemoryRegistry` backend (Blueprint slot 4) |
| `src/hai_context/memory/memoryfield.py` | semantic recall over agent-written memory (slot 4, fourth tier) |
| `src/hai_context/memory/composite.py` | the `hai` backend: routes a write to one tier, interleaves recall across all three |
| `src/hai_context/memory/plugin.py` | activation shim for `[plugins] modules` |
| `src/hai_context/memory/code_seed.py`, `skill_seed.py` | seed the memoryfield tier — one page per code capability, one per skill |

## Gate

`./.conductor-check` — `uv sync --locked`, `ruff check .`, `pytest tests`, then a
dirty-tree check. Closes with `OK: ruff pytest`.

## What breaks it

- The engine config's `[engine.llamacpp] host` moving back to the backend
  directly: discovery finds `:18703` and inference bypasses this proxy silently
  (`hai-os/machine/contracts/test_engine_reaches_the_proxy.py`).
- Taking a port OpenJarvis's engine registry probes by default (`8080`, `30000`,
  `11434`) — same silent bypass.
- An upstream that stops streaming OpenAI-shaped chunks.
- A `MemoryRegistry` rename in the fork behind `memory/anneal_backend.py`.
- The token file being absent or unreadable: every request is 401.
- Another process holding `:18710`: uvicorn cannot bind the guest door and the
  whole proxy exits with it.
- A `llama-server` started with `--tools`, `--mcp-servers-config` or
  `--ui-mcp-proxy` (or their `LLAMA_ARG_*` variables): a guest's prompt could run
  commands on the box (`hai-os/machine/contracts/test_llama_server_runs_no_tools.py`).

## Decisions

`BATCH.md` — Batch 1, including "over-budget is reported, not enforced" and the
decisions left to the owner. `hai-os/DECISIONS.md` D.9 — store ownership, which
gates `memory.plugin` entering `[plugins] modules`.
