# hai-context

HAI OS context manager: an OpenAI-compatible proxy sidecar (`:18701`) between the core and the model server — verbatim transcripts, scroll store with reversible eviction, token-budget assembly, visible compaction, tool-output pre-prune, llama.cpp KV-slot control. Any core points its engine `base_url` here; that is the whole integration.

Part of HAI OS — OpenJarvis (fork: EvolveJarvis) is the core; this is a sidecar. Build-week rules: `hai-os/RULES.md`.

## The proxy today

`hai-context` serves `/v1/*` on `127.0.0.1:18701`, forwards to the configured upstream
(llama-server, ollama, later the cloud key), streams the answer through chunk by chunk, and
records every request and response verbatim into SQLite. A core integrates by pointing its
engine `base_url` at it — no upstream edit.

Every request needs the shared local token (Spec 2 rule 5), as `Authorization: Bearer …`,
`api-key`, `x-api-key` or `x-hai-token`; anything else is refused with 401. The token is read
from a file, never a flag; it stops here and is never forwarded, and the transcript records it
as `<redacted>`.

```
HAI_TOKEN_FILE=~/.config/hai/token \
HAI_CONTEXT_UPSTREAM=http://127.0.0.1:8080 \
HAI_CONTEXT_DB=~/.local/share/hai/context/transcripts.sqlite3 \
  uv run hai-context
```

`HAI_CONTEXT_HOST` / `HAI_CONTEXT_PORT` move the port; the defaults are the values above.

## The scroll

Every chat turn crossing the port is kept verbatim in SQLite, indexed by FTS5. When a
session's live turns pass **80% of the window** (`HAI_CONTEXT_WINDOW`, default 8192), the
oldest contiguous run of turns is evicted as a *span* and one headline is left in its
place — turn range, count, token total, the opening of the first turn quoted, and the
recall URL. Nothing is summarised, rewritten or deleted: the rows stay where they were,
so eviction is reversible by construction.

| endpoint | answer |
| --- | --- |
| `GET /v1/context/sessions/{session}` | the scroll as the window sees it — live turns, one headline per evicted span, in sequence order |
| `GET /v1/context/spans/{id}` | that span expanded back: its turns, verbatim, in order |
| `GET /v1/context/search?q=…&session=…` | FTS5 over every turn, evicted ones included |

All three need the shared local token, like everything else on this port.

Token counts come from the upstream's own tokenizer (`POST {upstream}/tokenize`, which
llama-server has and ollama does not); when there is none, the count is `len/4` and the
turn records `token_source = estimate` so an estimate is never later read as a
measurement.

### Session key, and where it can diverge

An OpenAI-compatible request carries no session, thread or conversation field, so the
scroll derives one:

1. `X-HAI-Session` or `X-Session-Id` when the caller sends one — always preferred.
2. Otherwise `auto-<sha256 of the first system + first user message>`, which stays stable
   for the life of a conversation.

**Divergence risk.** The core truncates and consolidates its own history independently of
this sidecar, and its request is the only thing the sidecar sees. Two consequences, both
open until a caller sends a session id:

- If the core rewrites or drops its *opening* messages (a system prompt rebuilt per turn,
  an auto-compaction that replaces the first user message), the derived key changes and
  the conversation continues on a second scroll. Turns are never lost, but the span
  boundaries and the 80% trigger then apply per fragment.
- The eviction here is the scroll's own bookkeeping; it does not shrink what the core
  sends. Until a lane consumes `sessions/{session}` for assembly, the core's truncation
  and the scroll's eviction are two independent decisions over the same history.

A caller that sends `X-HAI-Session` avoids both.
