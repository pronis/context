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
