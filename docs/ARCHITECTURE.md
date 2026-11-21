# hai-context — ARCHITECTURE

## What it owns

Everything between the core and the model: the window. It is an OpenAI-compatible recording proxy on `:18701` that keeps every turn verbatim, evicts reversibly, applies one policy table, meters tokens, fences egress, and carries the cloud escalation lane.

Callers do their own work: a core integrates by pointing its engine `base_url` here and nothing else. This repo never reaches into the core, and never decides _whether_ to escalate — it is the transport for a verdict `hai-research` owns.

## Contract

- Spec: OpenAI `/v1`; Spec 2 rule 5 (shared local token); Spec 4 rule 2 (egress fence).
- Port: `127.0.0.1:18701`. `HAI_CONTEXT_HOST` / `HAI_CONTEXT_PORT` move it.
- Auth: the shared local token, read from `HAI_TOKEN_FILE`, never a flag. Accepted as `Authorization: Bearer`, `api-key`, `x-api-key` or `x-hai-token`; anything else is 401. The token stops here, is never forwarded, and the transcript records it as `<redacted>`.
- The guest door, a second listener in the same process on `127.0.0.1:18710` (`HAI_GUEST_PORT`), lends the local model to the people named in `~/.config/hai/sharing.json` (`HAI_SHARING_FILE`). It answers `GET /v1/models`, `POST /v1/chat/completions`, `GET /v1/search`, `POST /mcp`, the speech routes and `POST /v1/images/generations` only (plus the app's `POST /reviews`, which may carry `note` and `flagged`, and `GET /queue?model=` answering `{busy, owner_requests, friend_answered, friends_waiting}` as counts; a waiting stream hears `: queue-detail {owner_requests, friend_answered, friends_ahead}` before each `: queued n`), names a guest by the `Tailscale-User-Login` header `tailscale serve` adds (no header is 401, an unlisted login 403, sharing off 503, a spent daily cap 429), rebuilds the body from an allowlist (adding a short system note, `WEB_SEARCH_NOTE`, to a chat that offers the `web_search` tool, so the model does not claim to have no internet), appends a `Sources :` list (at most five URLs, in order) to a chat answer that drew on `web_search` results after the guest's last message and cites none of their URLs, streamed as one extra content chunk before the finish chunk, because the 35B ignores the note's request to cite, and stores only token counts (`guest_usage`). Its limits are `sharing.json` keys, each defaulting when absent or malformed: `requests_per_login` running or queued (1; one more is 429 `busy`), `max_body_bytes` (4 MB; past it 413 before the body is held), `card_reads_images` (`false`; a request carrying a picture goes to a box lent to that guest whatever model it names, and with none lent is 400 `no_vision` unless this is `true`), and `max_tokens` (4096). An answer's `max_tokens` is the lowest of the guest's own, that setting and the tokens left of the guest's day. A guest gone while queued gets no generation, and one gone mid-upload is dropped (499) without an error. The door's server keeps no access log: each line would be a time and the guest's tailnet address. An answer that ends without its usage (cut, or the guest left) is charged its messages' bytes / 4 as prompt. While llama-server's own port (`HAI_LLAMA_BACKEND`, `127.0.0.1:18713`) refuses, the model is unloaded until needed, and `GET /v1/models` lists the owner's `models` without asking the upstream, which would load it. Guests wait while an owner request to the local model is in flight; with `policy: stop` an owner request cuts a running guest answer, streamed (an `owner_priority` frame) or not (503 `owner_priority`). While a process other than llama-server holds an NVIDIA device node (`/dev/nvidia<N>`, read from `/proc/*/fd`, never by opening it, which would wake the card), a new guest chat is 503 `owner_busy` before the upstream is asked, and under `stop` a running one is cut within `GPU_POLL_S` (5 s); `gpu_yield: false` in `sharing.json` turns that off. The same scan, run every `GPU_POLL_S` by the door's lifespan whether sharing is on or not, stops `MODEL_UNITS` once when such a process appears and no answer is in flight (`Gate.watch_card`); the socket stays, so whatever asks next reloads the model and it stays loaded until the card is free again. `gpu_unload: false` turns that off, and `gpu_ignore` lists program names (prefixes of `/proc/<pid>/comm`) that never count for either. A caller sending `X-HAI-Model-Strict: 1` gets 404 `model_not_found`, naming the model shared now, for any `model` other than the loaded one (case-insensitive); without it a placeholder name (one not in `models`) is served by the first lent box with a chat model running (`BoxLane.offered`), else by the loaded card model; naming a listed model keeps the card. The guest `GET /v1/models` lists lent box models before the card's, because the guest app takes the first listed model when none is set. Every guest chat answer, streamed or not, carries `"model"`: the box model's last path part (`guest_name`) or the card's GGUF stem. The owner's door answers `local` the same way (`BoxLane.running`, first keyed box, else the card, with the same `model` field) and lists `local`'s `hai_own.name` as what answers now; the engine's own `local` on :18701 is untouched.
- The shared lane is the other direction: a model a friend lends this box. A chat naming `shared/<name>/<model>` is forwarded, after the same scroll recording and rewrites as any request, to `<url>/v1/chat/completions` of the remote `<name>` in `~/.config/hai/remotes.json` (`HAI_REMOTES_FILE`, read on every call; a missing or malformed file is no remotes, and an entry whose name is not `[a-z0-9-]{1,32}` or whose URL is not `https://` on a `*.ts.net` host is skipped). The call carries `content-type` and `X-HAI-Model-Strict: 1` and nothing else: no local token, no llama key. The body goes through the secrets pass and the egress descriptor and ledger row before it leaves, and the row is resolved when the stream ends. There is no money cap and no provenance filter (hai-os D.43). A remote's own refusal keeps its status and code with `<name>: ` before its message; an unreachable one is 502 `remote_unreachable` after 5 seconds; an unknown name is 404 `remote_unknown`. `GET /v1/models?shared=only` lists one `shared/<name>/<model>` entry per model each remote lends (asked at once, 3 seconds each), or one unavailable `shared/<name>` entry with the reason, and never asks the upstream, which on a box that loads its model when needed would load it: the cockpit's menu asks this when it opens. `GET /v1/models?shared=boxes` lists only the boxes plugged in here (`boxes.json`, `box/<box>/<model>`), never a remote, so it can be polled: the cockpit's GPU dot asks it every 30 seconds. The plain `GET /v1/models` is the upstream's own bytes and never asks a remote: the engine's health probe reads it with a 2-second timeout, and an offline friend kept the engine from starting while the two were merged. The engine needs no listing to use a shared model; it sends the name it is given.
- `GET /v1/guests/usage` is the cockpit's read of the door's token counts: per login, today (UTC day, the day the caps count by) and the last 30 days, each as prompt tokens, completion tokens and requests, beside the login's `daily_tokens` from `sharing.json` (`null` for a login since removed, and for a listed login the owner gave no daily cap, which `sharing.json` holds as an explicit `"daily_tokens": null`; a guest entry with no `daily_tokens` key at all is not a guest; a listed login with no use shows zeros). Only the `surface` principal reads it (401 with no token, 403 for any other); the door itself answers 404 there. It reads the local database and calls nothing out.

## How it enters OpenJarvis

Two ways, one live:

- The engine's `[engine.llamacpp] host = "http://127.0.0.1:18701"` — the whole proxy integration, no upstream edit.
- `hai_context.memory.plugin`, named in `[plugins] modules`, registers anneal-memory under `MemoryRegistry` key `anneal` and the agent's own pages under `memoryfield`, and a composite over both plus the engine's own sqlite documents tier under `hai`. Only the composite is ever built by the engine: every instantiation site reads one value, `[memory] default_backend`, so `default_backend = "hai"` is what turns the other tiers on. The store is whichever one `HAI_ANNEAL_MCP_COMMAND` names — required, never guessed (`DECISIONS.md` D.9, closed 2026-09-08).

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
| `src/hai_context/guests.py` | the guest door (`POST /v1/images/generations`: 403 `images_not_shared` unless `sharing.json` `images` is `true`, off by default, and `image_box` is in `boxes`; the owner always; the daily cap refuses a spent guest; images are not counted in `guest_usage`): sharing settings, the owner-first gate, per-guest token counts, the guests' web search through the host's SearXNG (`HAI_SEARXNG_URL`; `q`, `language` and `pageno` passed on as a form, `daily_searches` per login, 200 by default, counted in `guest_searches` with no query; when SearXNG errors or returns no results for a first page, the door runs hai-research's `search` subcommand, ddgs, as a subprocess, its `HAI_RESEARCH_SEARXNG_URL` removed since SearXNG was just tried, `SEARCH_TIMEOUT_S` 20 s, and a 502 only when both found nothing), and `POST /mcp` for the lent pages; the owner's own phone engine, calling back as him, gets `/mcp`, `/v1/search`, `/v1/audio/speech` and `/v1/images/generations` too, every switch on and uncapped (`OWNER_LENT`), and `OwnerDoor` answers the rest |
| `src/hai_context/guest_research.py` | the owner's hai-research lent as the `research` tool at the same `POST /mcp` (`sharing.json` `research`, on by default): hai-research's CLI in a subprocess, `ask --no-save --no-critic --where web --depth <depth> --max-sources N` (depth `normal` or `extended`; N from `HAI_GUEST_RESEARCH_SOURCES`, default 6 pages a pass; an extended run makes up to 4 passes), its model calls sent back through the door as the guest (`HAI_RESEARCH_PROXY`, `HAI_RESEARCH_HEADERS`), carrying the door's per-process key in `x-hai-lent-research` so they count against the guest's day but not against `requests_per_login` (a chat of that guest and the run's next step must not refuse each other; Tailscale Serve passes client headers through, so only the key, never the header name, is trusted) and its searches to the door's SearXNG (`HAI_RESEARCH_SEARXNG_URL`, from `HAI_SEARXNG_URL`; then hai-research's ddgs fallback), one run at a time across guests, a timeout per depth, the answer built from the digest and cited claims, a failure told without the CLI's text |
| `src/hai_context/guest_pages.py` | the owner's memoryfield pages lent read-only at the door's `POST /mcp`: `pages_search` and `pages_read` over the categories `sharing.json` `pages` lists (default the hai-write, hai-think and hai-research skills); a skill page answers with its `SKILL.md` from `hai-memoryfield/plugins`, any other with title and body only; JSON-RPC methods as `memory/mcp_server.py`, plain JSON answers, no session |
| `src/hai_context/gpu_speech.py` | transcription on this card: the hai-whisper worker (`HAI_SPEECH_GPU_URL`, default `127.0.0.1:18714`), the room check and the card lease; see Speech |
| `src/hai_context/remotes.py` | the shared lane: `remotes.json`, `shared/<name>/<model>` forwarding, the remote model list |
| `src/hai_context/memory/anneal_backend.py` | anneal-memory as a `MemoryRegistry` backend (Blueprint slot 4) |
| `src/hai_context/memory/memoryfield.py` | semantic recall over agent-written memory (slot 4, fourth tier) |
| `src/hai_context/memory/composite.py` | the `hai` backend: routes a write to one tier, interleaves recall across all three |
| `src/hai_context/memory/plugin.py` | activation shim for `[plugins] modules` |
| `src/hai_context/memory/code_seed.py`, `skill_seed.py` | seed the memoryfield tier — one page per code capability, one per skill |

## Speech

`BoxLane.transcribe` is the one path for `POST /v1/audio/transcriptions` (the owner's local services, the owner from another box, and a guest): it checks the size (`MAX_AUDIO_BYTES`), converts to wav, checks `language`, sends, and takes the box's glued partials out (`unglued`). The target is `transcribe_box` (`HAI_TRANSCRIBE_BOX`): `gpu` (the default) sends to the hai-whisper worker on this machine, any other value sends to the box `speech_box` names (the Tiiny; its ASR model is `transcribe_model`). The worker's model is `whisper_model` (`HAI_WHISPER_MODEL`, default `large-v3-turbo`).

- **Room.** Before the clip goes to the worker, `GpuSpeech.fits` judges the model's need (`whisper_need_mib`, `HAI_WHISPER_NEED_MIB`, else 1600 MiB for large-v3-turbo and 5000 for any other) against the card: llama-server asleep (its port refuses) means the whole card is free; awake, `nvidia-smi` is asked for free memory (the card is awake anyway); unreadable means no room.
- **Lease.** With room, the clip goes at once. Without, `Gate.lease` waits until no owner or guest request is in flight, holds guests in the queue and the owner's chat requests in `Gate.clear` (called before `owner_start` in `app.py` and `own.py`), unloads llama-server (`unload_model`) and transcribes. The lease and the warm worker are kept until no clip has come for `whisper_keep_s` (`HAI_WHISPER_KEEP_S`, default 30 s; 0 releases after each clip), so live captions sending a clip every ~11 s pay one swap per meeting instead of one per clip; then the worker is stopped and the lease released, in that order, by `GpuSpeech._give_back`. A cancelled clip still counts as the last one. While it is held the owner's chat on this card waits in `Gate.clear` and guests stay queued. llama-server loads again on the next request.
- **Fallback.** A worker that cannot be reached, times out or answers 5xx hands the clip to the box when one is available to the caller (the owner: any box with a key; a guest: a box the owner lends), else the answer is a 502 or 504 that says the worker failed. A 4xx from the worker (the clip itself refused) is returned as it is. The log line `transcription answered by <gpu|box>` says which target heard it.
- **Images.** `BoxLane.image` makes `POST /v1/images/generations` (JSON `prompt`, `size` `WxH` default 512x512, `n` 1, `response_format` `b64_json`; answer `{created, data:[{b64_json}]}`) on `image_box` (`HAI_IMAGE_BOX`, default `tiiny`) with `image_model` (`HAI_IMAGE_MODEL`, default `Tongyi-MAI/Z-Image-Turbo`) through the box's `/v1/image/generate`, never a cloud model; a model not running is started as for speech (`_voice`). Width and height are multiples of 16 and ceil_to_32(w/16 * h/16) is at most 9216. The box runs one request at a time, so unlike speech an image holds the box's gate: the owner's turn as an owner request, a guest's as a queued guest turn (503 `queue_timeout` past `queue_wait_s`). A 200 that is not a PNG is 502 `box_error`.
- **Guests.** `sharing.json` `speech` (default true, off only for `false`) lends transcription, whatever else is lent; the daily token cap still refuses a spent guest. Speech synthesis (`POST /v1/audio/speech`) is still the lent box's alone.
- **The card's other users.** `gpu_users` ignores `hai-whisper` as it does llama-server, so a transcription does not unload the model or hold guests as a game does.

## Gate

`./.conductor-check` — `uv sync --locked`, `ruff check .`, `pytest tests`, then a dirty-tree check. Closes with `OK: ruff pytest`.

## What breaks it

- The engine config's `[engine.llamacpp] host` moving back to the backend directly: discovery finds `:18703` and inference bypasses this proxy silently (`hai-os/machine/contracts/test_engine_reaches_the_proxy.py`).
- Taking a port OpenJarvis's engine registry probes by default (`8080`, `30000`, `11434`) — same silent bypass.
- An upstream that stops streaming OpenAI-shaped chunks.
- A `MemoryRegistry` rename in the fork behind `memory/anneal_backend.py`.
- The token file being absent or unreadable: every request is 401.
- Another process holding `:18710`: uvicorn cannot bind the guest door and the whole proxy exits with it.
- A `llama-server` started with `--tools`, `--mcp-servers-config` or `--ui-mcp-proxy` (or their `LLAMA_ARG_*` variables): a guest's prompt could run commands on the box (`hai-os/machine/contracts/test_llama_server_runs_no_tools.py`).
- Any header, token or key added to the shared lane's outbound call: it leaves for a machine this box does not run, so only `content-type` and the strict header may cross (`tests/test_shared_lane.py`; `hai-os/machine/contracts/ test_every_outbound_route_is_fenced.py` requires the redaction, descriptor and ledger steps on it).
- The guest door's `X-HAI-Model-Strict` check: without it a friend who swapped the loaded model answers under the old name, and the egress row would say `match`.
- A remote's URL pointing off the tailnet: `remotes.py` accepts only `https://` on a `*.ts.net` host, because the lane trusts the peer to name the caller by its Tailscale login.

## Decisions

`BATCH.md` — Batch 1, including "over-budget is reported, not enforced" and the decisions left to the owner. `hai-os/DECISIONS.md` D.9 — store ownership, which gates `memory.plugin` entering `[plugins] modules`.
