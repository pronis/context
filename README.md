# context

Pronis context manager: an OpenAI-compatible proxy sidecar (`:18701`) between the core and the model server — verbatim transcripts, scroll store with reversible eviction, a one-table policy (pinned blocks, section budgets, visible compaction), tool-output pre-prune, llama.cpp KV-slot control. Any core points its engine `base_url` here; that is the whole integration.

Part of Pronis — OpenJarvis (fork: engine) is the core; this is a sidecar. Build-week rules: `pronis/RULES.md`.

## The proxy today

`pronis-context` serves `/v1/*` on `127.0.0.1:18701`, forwards to the configured upstream (llama-server, ollama, later the cloud key), streams the answer through chunk by chunk, and records every request and response verbatim into SQLite. A core integrates by pointing its engine `base_url` at it — no upstream edit.

Every request needs the shared local token (Spec 2 rule 5), as `Authorization: Bearer …`, `api-key`, `x-api-key`, or `x-pronis-token`; anything else is refused with 401. The token is read from a file, never a flag; it stops here and is never forwarded, and the transcript records it as `<redacted>`.

```
PRONIS_TOKEN_FILE=~/.config/pronis/token \
PRONIS_CONTEXT_UPSTREAM=http://127.0.0.1:18703 \
PRONIS_CONTEXT_DB=~/.local/share/pronis/context/transcripts.sqlite3 \
  uv run context
```

`PRONIS_CONTEXT_HOST` / `PRONIS_CONTEXT_PORT` move the port; the defaults are the values above.

## The scroll

Every chat turn crossing the port is kept verbatim in SQLite, indexed by FTS5. When a session's live turns pass **80% of the window** (`PRONIS_CONTEXT_WINDOW`, default 8192), the oldest contiguous run of turns is evicted as a _span_ and one headline is left in its place — turn range, count, token total, the opening of the first turn quoted, and the recall URL. Nothing is summarised, rewritten or deleted: the rows stay where they were, so eviction is reversible by construction.

| endpoint | answer |
| --- | --- |
| `GET /v1/context/sessions/{session}` | the scroll as the window sees it — live turns, one headline per evicted span, in sequence order |
| `GET /v1/context/spans/{id}` | that span expanded back: its turns, verbatim, in order |
| `GET /v1/context/search?q=…&session=…` | FTS5 over every turn, evicted ones included |
| `POST /mcp` | `claude-code` only: the memory server of every coding session on this box, one JSON-RPC message per request, see [Memoryfield](#memoryfield-and-pronis-memory) |
| `POST /v1/context/drop-text` | `scheduler` only: `{"days": N}` empties the chat log's text older than N days, see below |

All three need the shared local token, like everything else on this port.

## The policy

What may leave the window, in what order, and when the headlines themselves fold is one table, `policy.POLICY` — nothing off the shelf carries it, so it is kept small and explicit rather than configurable:

| row | value |
| --- | --- |
| sections | `identity` (role `system`), `task` (`name: task`), `retrieved` (role `tool`), `history` (the rest). A message with `name` set to a section name goes there. |
| pinned | `identity`, `task` — never evicted, never compacted, whatever they cost |
| budgets | `identity` 10%, `task` 10%, `retrieved` 15% of the window; `history` gets what is left under the 80% line |
| evict order | `retrieved` first, then `history`, oldest turns first; the newest two turns always stay |
| evict at | live turns above 80% of the window, or a budgeted section above its share |
| compact after | 4 loose headlines; the fifth folds them all into one compaction marker |

A compaction is the marker entry `[compacted] turns a-b (n spans, m turns, t tokens)` in the session view, standing where the headlines stood. Everything under it is kept: the spans, their headlines and every turn stay in place, and a session shows one marker — the next compaction takes over the last one's spans, and the superseded marker stays on record. The view also reports `sections`, `budgets` and `over_budget` (a pinned block past its share is reported, never cut).

| endpoint | answer |
| --- | --- |
| `GET /v1/context/compactions/{id}` | the marker with its spans and every turn under it, verbatim |
| `POST /v1/context/compactions/{id}/restore` | puts the headlines back in the view; the marker stays, dated `restored_at` |

Token counts come from the upstream's own tokenizer (`POST {upstream}/tokenize`, which llama-server has and ollama does not); when there is none, the count is `len/4` and the turn records `token_source = estimate` so an estimate is never later read as a measurement.

### Session key, and where it can diverge

An OpenAI-compatible request carries no session, thread or conversation field, so the scroll derives one:

1. `X-Pronis-Session` or `X-Session-Id` when the caller sends one — always preferred.
2. Otherwise `auto-<sha256 of the first system + first user message>`, which stays stable for the life of a conversation.

**Divergence risk.** The core truncates and consolidates its own history independently of this sidecar, and its request is the only thing the sidecar sees. Two consequences, both open until a caller sends a session id:

- If the core rewrites or drops its _opening_ messages (a system prompt rebuilt per turn, an auto-compaction that replaces the first user message), the derived key changes and the conversation continues on a second scroll. Turns are never lost, but the span boundaries and the 80% trigger then apply per fragment.
- The eviction here is the scroll's own bookkeeping; it does not shrink what the core sends. Until a lane consumes `sessions/{session}` for assembly, the core's truncation and the scroll's eviction are two independent decisions over the same history.

A caller that sends `X-Pronis-Session` avoids both.

## TokenJuice

A tool output (any turn landing in the `retrieved` section) over the floor — 2 KB by default, `PRONIS_CONTEXT_ARTIFACT_FLOOR` bytes when set — is stashed verbatim under its own SHA-256 and replaced by a short preview carrying a `⟦tj:<hash>⟧` marker before it ever reaches the scroll — the token count recorded for that turn, and the section budget it counts against, are the preview's, not the raw output's. The original is never lost, only moved out of the window. Anything at or under the floor is recorded untouched; stashing it would cost more than it saves. `context.tokenjuice.squeeze` is the primitive; `record()` in `app.py` calls it for every retrieved-section turn on its way onto the scroll, which is the "tool-output pre-prune" this port is meant to do. What crosses to the upstream is still the caller's own request body, forwarded verbatim (the R10 benchmark section below notes the same gap for eviction) — pre-prune only shrinks what this port tracks and stores.

| endpoint | answer |
| --- | --- |
| `GET /v1/context/juice/{hash}` | the stashed original, whole |
| `GET /v1/context/juice/{hash}` with `Range: bytes=start-end` | that byte slice, `206` with `Content-Range` |

Same content stashed twice lands on the same row — a `Range` header follows RFC 9110 §14.1.2 (`start-end`, `start-`, `-suffix`); anything else, or past the end, is `416`. Needs the shared local token, like everything else on this port.

## The token meter

Every recorded exchange carries its reply's own model and token counts (`model`, `prompt_tokens`, `completion_tokens`, `total_tokens`), written when the reply ends. `TranscriptStore.tokens_spent` sums the totals in a window, decoding the reply of a row from before the counts were kept and counting a reply without usage as zero — never estimated. pronis R9's daily token budget gate reads it: an unknown spend must read as infinity, so the gate needs a real number or nothing at all. Nothing in pronis calls it yet; that wiring is a separate decision.

| endpoint | answer |
| --- | --- |
| `GET /v1/tokens/spent` | `{day, since, until, tokens_spent}` for today |
| `GET /v1/guests/usage` | `surface` only: per guest login, `{daily_tokens, today, last_30_days}` token counts and requests |

`since`/`until` bracket the owner's local calendar day, not UTC's, converted to the UTC bounds `started_at` is stored in — drawn proxy-side so every caller gets the same day regardless of its own timezone. Needs the shared local token, like everything else on this port.

## How long the chat log keeps its text

Every request and reply is kept word for word in `transcripts.sqlite3`. An agent sends its whole conversation again at each step, so on a box used all day that grows by about half a gigabyte a day. The Background panel's **trim-model-log** job limits it: once a day it asks this service (`POST /v1/context/drop-text` with `{"days": N}`, the `scheduler` token only) to empty the two bodies of every exchange older than its number of days, and the row keeps when, who, status, headers, model and token counts. The job is off until you switch it on, with 7 days unless you set another number in the panel. The text cannot be brought back.

Each call empties old rows one at a time for at most 50 seconds and says whether any are left; the job asks again until none is. The freed space is used again by new rows, but the file itself does not shrink. To give the space back to the disk, once, with room for a second copy of what is left:

```sh
systemctl --user stop pronis-context
python3 -c 'import sqlite3, sys; sqlite3.connect(sys.argv[1]).execute("VACUUM")' ~/.local/share/pronis/context/transcripts.sqlite3
systemctl --user start pronis-context
```

## Artifacts, progressive tool schemas, and the compacted retry

A field survey of context-management mechanisms (PRD P1) named three more, beside TokenJuice's own pre-prune — `context.artifacts`, `context.toolschemas` and `context.retry`. All three are pure functions over a request body, tested against a fake upstream and a fake tool set; only the last is on the default request path.

**Artifacts** (`artifacts.py`) generalise TokenJuice's stash with a configurable floor and a callable tool instead of an HTTP endpoint a human has to know about: `squeeze_tool_messages` stashes any tool-role message over a given floor the same way `squeeze` does, and `with_fetch_tool` adds a `fetch_artifact` function schema — `digest`, `start`, `end` — once something has actually been stashed, so a model that sees a `⟦tj:<hash>⟧` marker can ask for more of it itself.

**Progressive tool schemas** (`toolschemas.py`) group `tools` into skills by name — the part before an MCP-style `__`, or the whole name when there is none — and cut the description of a tool already called in the request's own history, and not named in the latest user turn, to its first line. Its `parameters` stay: a model that gets a tool without them calls it with `{}`. A tool not called yet crosses whole. `compact_tools` runs only on a chat request that carries `tools`, goes to a local model (a pass-through cloud model has its own, larger window) and is past `PRONIS_TOOL_COMPACT_SHARE` (default 0.5) of the probed window, by the scroll's own count of its messages plus a quarter of the tools' JSON length. Below that the tools cross whole: a tools block that changes between steps moves the prompt prefix, and a hybrid model such as Nemotron 3 Nano can roll its cache back only to a checkpoint at a user message, so llama-server re-reads the whole prompt each step (D.112).

Compaction begins at a request's _second_ call. A model that has been handed a name with no `parameters` cannot call that tool correctly, and nothing re-sends the schema afterwards, so stripping a request that has landed no tool call of its own buys a blind call rather than a saving: measured on 2026-09-18, the request that produced `read_file {"path": "greet.py"}` straight at llama-server produced `read_file {}` through the proxy. A request whose history carries no `tool_calls` therefore crosses whole, and the saving starts from the turn after. The compacted retry below passes `force=True` to compact one anyway, because there the alternative is no answer at all.

**The compacted retry** (`retry.py`) is what a context-length rejection from the upstream gets: `is_context_length_error` reads the status and body for the wording real servers use (llama.cpp, vLLM, OpenAI-compatible), and on a match `compact_body` applies both mechanisms at once and at their most aggressive — every tool message squeezed regardless of size, every tool schema stripped regardless of relevance — for one retry. A retry that gets through answers as if it had the first time. One that does not gets a `422` naming exactly what did not fit — `policy.Policy.breakdown()`, the same per-section accounting the R10 benchmark prints to a terminal, as JSON — instead of the upstream's own error text.

## llama.cpp KV-slot control

A compaction folds loose headlines into one marker; undoing it (`POST .../restore`) should not cost the upstream a full prompt replay. Around both — the proxy's own compaction and its restore — `context.slots.SlotClient` calls llama-server's `POST /slots/{id}?action=save|restore`. There is nothing on the OpenAI-compatible wire that says which slot served a session, so the mapping (`slot_id_for`) is a hash of the session key — correct only when the server runs a single slot (`-np 1`, `PRONIS_CONTEXT_SLOT_PARALLEL` default `1`), which is Pronis's one-owner, one-active-session premise. A slot call failure never blocks the request it rides on: the KV cache is a speed optimization, the scroll's SQLite rows are the source of truth. Run llama-server with `--slots --slot-save-path
<dir>` for this to do anything.

## R10 benchmark

PRD R10 — "the benchmark that fails when the context layer does not fit an 8k local model" (Blueprint slot 12). `scripts/r10_benchmark.py` starts a real llama-server (CPU, the Qwen3-0.6B test GGUF), drives a scripted session through the real proxy, and reads back `scroll.section_tokens` — identity, pinned task, retrieved tool schemas, working-set history — tokenised by the upstream's own `/tokenize`, never the chars/4 estimate. It asserts a golden session fits the window, and that a deliberately oversized pinned block is caught and reported with the same per-section breakdown — proving the loud-failure path is not dead code. Not a pytest test: a sandboxed test's own network namespace cannot reach a server started outside its call, so this is a standalone script that starts the server itself and drives it in one process.

```
python3 scripts/r10_benchmark.py
```

Known gap the benchmark documents rather than hides: the proxy does not yet trim what actually crosses to the upstream on eviction (README, "the scroll's own bookkeeping"), so this checks the assembled and tracked context against the window, not the raw forwarded prompt — the server is given real headroom (`LLAMA_CTX_SIZE`, default 16384) so the scripted requests always complete.

## The cloud escalation lane

Spec 5 Stage 4's `escalate` verdict has two lanes; this port is the first one's transport. R4 decides that a task is beyond the local model, and says so on the request — `X-Pronis-Escalate: <purpose>`, with `X-Pronis-Escalate-Reason` and `X-Pronis-Task`. Nothing else triggers a cloud call: no header, no egress. This port never decides to escalate (RULES, "one escalation contract").

**The model is ours, and known before the request leaves.** OpenRouter is transport; the model comes from a small pinned table in `cloud.py`, one row per purpose, so the destination can be named in advance and B8's egress descriptor can carry it. The caller's own `model` field is ignored. An unknown purpose is a `400` — a call whose destination we cannot name does not leave.

| purpose | pinned model | override |
| --- | --- | --- |
| `reason` | `deepseek/deepseek-v4-pro-0813` | `PRONIS_CLOUD_MODEL_REASON` |
| `code` | `qwen/qwen3-coder` | `PRONIS_CLOUD_MODEL_CODE` |
| `long-context` | `z-ai/glm-5.3-flash` | `PRONIS_CLOUD_MODEL_LONG_CONTEXT` |
| `cheap` | `deepseek/deepseek-v4.1-flash` | `PRONIS_CLOUD_MODEL_CHEAP` |
| `selfhost` | `qwen/qwen3.8-27b` | `PRONIS_CLOUD_MODEL_SELFHOST` |
| `wrap` | `google/gemma-4-31b-it` | `PRONIS_CLOUD_MODEL_WRAP` |
| `auto` | `openrouter/auto` | opt-in only: `PRONIS_CLOUD_ALLOW_AUTO=1` |

The gateway may escalate for any purpose. Any other principal may escalate only for the purposes `PRINCIPAL_PURPOSES` in `cloud.py` names: today the scheduler, for `wrap`, which is how Pronis's hourly anneal wrap gets compressed, and research, for `reason` and `cheap`, which its source critic and skill drafts use (pronis D.83).

Interim picks favoring cost over the prior top-tier pins (the owner 2026-09-05): these OpenRouter slugs and prices are unverified against the live API (no network reaches OpenRouter from this sandboxed process) and are corrected at the first real call — via the env override above — which is the owner's to make. `auto` picks its model after the request has left, so nothing in the table can name that destination in advance; it is priced at the table's ceiling and the upstream's own reported cost overrides that in the ledger.

The table is fed by the Router's skill→model binding where one exists; until then these are the defaults. LiteLLM Router is deliberately absent: it earns its place when multi-provider cooldown is a real problem, and one provider is not that (decision 2026-09-01).

**Every cloud call is a logged exception.** One R8 ledger row per attempt — sent, refused or failed — with model, purpose, reason, prompt and completion tokens, cost, and where the cost number came from (`upstream` when OpenRouter reported it, else the price table, in the `token_source` idiom used elsewhere here).

**The egress fence, in the two halves Spec 4 rule 2 puts it in.** Provenance is enforced _at retrieval_: the cloud-bound prompt is assembled from `ScrollStore.retrieve(session, exclude_provenance=…)`, which excludes `texting:*` and `vault:*` turns and has **no default** for that argument — an unfiltered cloud-bound retrieval raises rather than sending the texts. A message tags itself with a `provenance` field; anything silent is the owner's own words. Secrets and PII are then caught by a regex pass at the exit (`egress.PATTERNS`): the backstop a string-and-destination check can actually do, never a substitute for the provenance rule. What crosses to OpenRouter is that assembled, filtered, redacted body — not the caller's own, which stays verbatim on the scroll.

**Budget caps are hard stops, checked before the call is built.** Per day and per task, against the ledger's own rows, priced from the pinned table plus a reserved answer length. Over either cap is a `402` and a `blocked` ledger row; nothing leaves. The day and month caps also count what the owner's other boxes spent: each ledger writes its own totals to `.pronis-shared/spend/<hostname>.json`, which Syncthing carries, and reads the others' (`Ledger.other_boxes`). `spent_today_usd` and `spent_this_month_usd` on `/v1/cloud/ledger` are that sum, with each other box's share under `other_boxes`. A box with no shared folder counts itself alone.

**The key is never on disk here.** Read at proxy start from systemd-creds (`$CREDENTIALS_DIRECTORY/openrouter`, i.e. `LoadCredential=openrouter:…`) or `OPENROUTER_API_KEY`, held only in this process, kept out of every dataclass repr, and recorded as `<redacted>` in the transcript. No agent process sees it: agents talk to this port with the shared local token, and the cloud key stops here like the local one does. Unconfigured is the normal state — an escalation then fails loudly with `503`.

```
PRONIS_CLOUD_ALLOW_AUTO=  \
PRONIS_CLOUD_DAY_USD=2.00 PRONIS_CLOUD_TASK_USD=0.50 \
  systemd-run --user -p LoadCredential=openrouter:/root/openrouter.key uv run context
```

| endpoint | answer |
| --- | --- |
| `POST /v1/chat/completions` with `X-Pronis-Escalate: <purpose>` | the cloud answer, non-streaming |
| `GET /v1/cloud/ledger` | R8's cockpit row: the calls, the caps, today's spend, the pinned table |
| `GET /v1/cloud/egress` | the egress descriptors as they happen (SSE), for a cockpit watching live |

The lane is non-streaming on purpose: the ledger entry is part of the contract and `usage` only arrives with the completed answer. An escalation is a rare exception, not the hot path.

## Nothing leaves unannounced

Every request bound for a non-local upstream is described **before** it is sent. The descriptor is five fields — assembled after the provenance filter and the redaction pass, so it describes the body that actually goes on the wire:

| field | value |
| --- | --- |
| `service` | the host it is going to, e.g. `openrouter.ai` |
| `model_requested` | the model from the pinned table — B7 pins one per purpose, so the real destination is nameable in advance |
| `model_selection` | `pinned`, or `auto` when the table entry is the opt-in `openrouter/auto` and no one can name the model until after the send |
| `data_kinds` | the sections in the body (`identity`, `task`, `retrieved`, `history`) plus any foreign `provenance:<tag>` |
| `reason` | what R4 gave on `X-Pronis-Escalate-Reason` |
| `risk` | `low` for system scaffolding only, `medium` for the owner's conversation, `high` for tool output or foreign provenance — **one level higher on an `auto` route** |

It is written to the R8 ledger's `egress_events` table before the request is built, and published on `GET /v1/cloud/egress` (SSE) so the cockpit shows what is leaving while it leaves. The ledger row is the record; the stream is best-effort and a subscriber that stops reading drops events rather than holding up the call.

**The promise is checked against the answer.** When the response comes back, the model it reports is written to the same row and compared with the one announced: `match`, `mismatch`, or `unreported` when the upstream named none (or never answered). A row still `pending` is a request that left and never resolved. `auto` is exactly the case where a mismatch is expected, which is why the descriptor says so before sending.

## Privacy mode

`PRONIS_CONTEXT_LOCAL_ONLY=1` refuses to **construct** a non-local upstream — not to call one. With a cloud key present, the proxy still starts and answers locally: it builds no cloud upstream, logs why at start, and both cloud lanes (escalation and pass-through) answer 503 `privacy_mode` with the same text. Privacy mode ships on, and a person may add a key later, so a key alone never takes the box down (pronis D.199). A non-loopback `PRONIS_CONTEXT_UPSTREAM` is different: the proxy has nothing local to answer with, so `create_app` raises `LocalOnlyError` at boot. `CloudUpstream.__init__` and the double shot's refiner still raise if anything builds one. The text, whichever way it surfaces:

```
privacy mode (PRONIS_CONTEXT_LOCAL_ONLY=1) refuses to construct the non-local upstream
'openrouter.ai', enabled by the cloud key in CREDENTIALS_DIRECTORY/openrouter or
OPENROUTER_API_KEY. Remove that line, unset PRONIS_CONTEXT_LOCAL_ONLY, or name the service in
PRONIS_CONTEXT_LOCAL_ONLY_EXEMPT (exemptions now: none).
```

Privacy mode comes in two strengths. `PRONIS_CONTEXT_LOCAL_ONLY=cloud` refuses the cloud only: a friend's box in `remotes.json` still answers, being a person the owner chose (what a new box ships with, pronis D.199). `PRONIS_CONTEXT_LOCAL_ONLY=1`, the meaning it always had, is strict: friends' boxes are refused too, unless named in the exemptions. Any other non-empty word than `0` reads as strict, never as off. `GET /v1/cloud/ledger` says which (`local_only`, `strict`).

Both upstreams are covered: the escalation lane, and `PRONIS_CONTEXT_UPSTREAM` when it points anywhere but loopback (a LAN address is somebody else's machine and counts as egress). `PRONIS_CONTEXT_LOCAL_ONLY_EXEMPT` is a comma-separated list of service hostnames, **empty by default** — a service leaves the box only because it was named.

In either strength, the exceptions are the owner's own machines (next two sections): an inference box on a point-to-point USB link, and his other boxes on the tailnet. Both count as local and privacy mode lets them through.

## The owner's own box (the box lane)

A second machine of the owner's that runs models, today a Tiiny AI Pocket Lab, plugged into this one by USB-C, sits beside the local llama-server rather than replacing it: both can hold a model at once. `src/context/boxes.py`, decision D.105 in pronis.

- `~/.config/pronis/boxes.json` (`PRONIS_BOXES_FILE`) names each box: `{"boxes": {"tiiny": {"url": "http://172.16.7.177", "host": ""}}}`. The URL must be plain HTTP to an IPv4 address in 172.16.0.0/12, the range the USB link takes; anything else, a LAN address included, is skipped, since the box's HTTP carries prompts and its key in clear. `host` is an optional `Host` header for a box whose gateway routes on one.
- A whole (non-streamed) reply from a Tiiny is fetched from it as a stream and assembled here with `thinking.gather`, because the box cuts a non-streamed reply at 600 seconds and never a streamed one (measured 2026-11-26); the caller still gets one ordinary JSON answer, and the stored exchange holds the streamed request and the assembled reply.
- Its key is `~/.config/pronis/credentials/box-<name>` (`PRONIS_BOX_KEY_DIR`), read per call and sent to that box only.
- A chat naming `box/<name>/<model>` goes to the box under that model's own id, stored like any exchange, with no redaction, egress row or cap. Owner requests to a box hold a `Gate` of the box's own, so a guest on the door waits for the owner there as on this card; the hold starts as soon as the route reads the `box/` model, before the request's recording and rewrites, which can take over a second.
- The gate (`gate.py`) is also the guests' queue, one per model: owner requests are never held there (the model server queues them itself, in arrival order), guests go one at a time, logins taking turns, behind the owner as `sharing.json` `priority` says (`strict`, or `turns` after `guest_turn_after` owner requests). A streaming guest that must wait gets `: queued <n>` SSE comments every 5 s (n = requests ahead) and, past `queue_wait_s`, a `queue_timeout` error frame. `GET /v1/guests/queue` (the `surface` principal) shows who runs and who waits, by login, whether a background request is in flight (`background`), and `cloud_in_flight`, the cloud passthrough calls under way (they skip the gate), so a restart can wait for every model call; each box also carries `pace` (`busy`, `waiting`: requests waiting out its rest, `rest_s`: seconds of rest left), which the cockpit's model menu shows on the box's group.
- A background request (`x-pronis-priority: background`; `x-pronis-kind: code`, which only the coding lane and scheduled jobs send, so a lane run on code older than its priority mark still goes last, 2026-12-10; or any request not sent on purpose by a person: only the `surface`, `cockpit`, `phone`, `gateway`, `jarvis` and `research` principals, the owner's door (`tailnet:<login>`) and a request marked `x-pronis-priority: owner` count as him, so a caller whose mark is lost waits instead of skipping the box's rest, 2026-12-12) waits in the gate as `background_yield` says, and, while `sharing.json` `owner_first` is true (off unless the owner turns it on), a running one is cut when an owner request arrives (D.166): `Gate.background_start` hands the box lane an event that `owner_start` sets, the lane closes the upstream call, records `owner_first` on the exchange and answers `503` with `Retry-After: 60` and error code `owner_first`. A stream that already sent its headers ends with an `owner_first` error frame and `[DONE]` instead. One still waiting for the box (its rest, or the call before it) gives way the same way before it is sent, and owes the box no rest. A box's rest (`Pace` in `gate.py`: `max(pause_s, worked × rest_ratio)`) ends at a time kept in `~/.local/state/pronis/box-rest.json` (`PRONIS_BOX_REST_FILE`), read back at start-up. A person's request (not background) waits only `person_rest_ratio` of it, at most `person_rest_max_s`, never under `pause_s`, and goes ahead of background requests still resting; the skipped part is carried onto the rest after it, never more than the longest single rest skipped (`boxes.json`; absent keys mean the whole rest). No rest, carried part and one read back at start-up included, runs past `rest_max_s` (300 s when absent). Under `nobody` a background request is an owner request and is never cut.
- `GET /v1/models?shared=only` lists each box's installed chat models as `box/<name>/<id>` with `pronis_box: {box, available, loaded}`, or one greyed entry with the reason (no key, locked, unplugged).
- `GET /v1/window?model=<name>` says how many tokens the model that name reaches holds: a box's model as the box last listed it (`any-local` counts the largest box plugged in), otherwise this card's window as far as known (`source`: `box`, `measured` or `configured`). It never asks llama-server, which would load its model; the coding lane's `ctx` runner sizes the files it shows by it.
- `POST /v1/route {"kind", "weight"}` (or `{"text", "image"?}`, sorted by the rules), with the talk's `last` answer kept while the kind holds and the weight does not rise, names the model a "best" turn goes to and why, read only (`docs/ARCHITECTURE.md`, "Best").
- `POST /v1/boxes/<name>/load {"model": id}` (the `surface` principal only) stops the other chat models running there, starts the one asked, and returns once a one-token answer proves it runs, or 504 when it never does (a model the box has no room for).
- The guest door lends a box's loaded models when `sharing.json` `boxes` names it, under the name's last path part (`Qwen/Qwen3-8B` reads `Qwen3-8B`). The graphics-card watch never holds a box model back.
- Speech: `POST /v1/audio/speech` (JSON `input`, optional `response_format`) and `POST /v1/audio/transcriptions` (multipart `file`) go to the box named by `PRONIS_SPEECH_BOX` (default `tiiny`), for any local token (a clip or an image skips the box's rest only when a person sent it, by the same rule as a chat) and for a guest the owner lends that box to. The model and voice are the owner's, whatever the caller names: `PRONIS_SPEECH_MODEL` (default `hexgrad/Kokoro-82M`), `PRONIS_SPEECH_VOICE` (default `ff_siwis`, French) and `PRONIS_TRANSCRIBE_MODEL` (default `Qwen/Qwen3-ASR-1.7B`). A voice model not running is started beside the chat model, which keeps running. Speech always comes back as wav (24 kHz mono from the Tiiny), whatever `response_format` asks, because the Tiiny's own OpenAI speech route fails for Kokoro and its native `/v1/synthesize` makes only wav. A clip that is not wav (a browser's webm, an mp3, an m4a) is turned into 16 kHz mono wav with `ffmpeg` first, since the Tiiny's speech to text hears only wav and answers an empty transcript for anything else; without `ffmpeg` such a clip is refused with a 503 naming it. `POST /v1/audio/transcriptions/warm` (no body) is for a microphone that has just opened: it loads the speech model on this machine's card, so the first clip does not wait for it. It answers `{"warm": true}` once loaded, and `{"warm": false}` when a box does the transcribing or the model does not fit beside the chat model; for a guest it is allowed as a clip is, and not counted. A transcript comes back as `{"text"}` with the box's glued streaming partials taken out. Text is capped at 4000 characters and a clip at 25 MB, and speech skips the box's gate, since the box queues a short request beside a running chat.
- Video length: the Tiiny sends a clip in fragments under a header that says 0 s, which a phone's gallery shows as 59:59. The door rewrites it with `ffmpeg` before answering `POST /v1/videos/generations`, without encoding it again; without `ffmpeg` the clip goes out as it came, and a log line says so.
- Images: `POST /v1/images/generations` (JSON `prompt`, `size`, `n` 1) makes one PNG on `PRONIS_IMAGE_BOX` (default `tiiny`) with `PRONIS_IMAGE_MODEL` (default `Tongyi-MAI/Z-Image-Turbo`), never in the cloud. At the guest door: always for the owner, for a guest only with `sharing.json` `images: true` and the box lent. On this proxy, for a local principal (the owner's desktop engine): the box plugged in here, else, when it is absent or unreachable, the door of another of the owner's nodes that holds it (`OwnLane.image`), else 404 `no_image_box`. Unlike speech it holds the box's gate, since the box runs one request at a time.

The box's HTTP contract was read from third-party clients' source, not from the vendor; `machine/scripts/tiiny_probe.py` in pronis settles it against a real unit.

## The owner's other boxes (the own lane)

Every box of the owner's uses every other one's local models: its card's model and any box plugged into it. `src/context/own.py`, D.105 amended 2026-11-02. Nothing is configured: who the owner is comes from `tailscale status --json`, the user that owns this node.

- On the box that serves, the guest door answers a request whose `Tailscale-User-Login` is that user's as the owner (`OwnerDoor`), sharing on or off: `GET /v1/models` (`local`, this card's model, plus every `box/<name>/<model>`), `POST /v1/chat/completions` (no cap, no count, holding guests back as any owner request does) and `POST /v1/load` (a box model).
- On the box that uses, every online, untagged node the same user owns is a remote named by its first DNS label, at `https://<node>:<PRONIS_GUEST_PORT>` (`OwnLane`). Its models are listed as `shared/<node>/<model>` with `pronis_shared: {remote, own: true, available, loaded}`; a node whose door does not answer (a phone) is left out. A chat on one is stored like any exchange, with no redaction, egress row or cap, and nothing that authenticates this box crosses. A `remotes.json` entry of the same name is shadowed.
- The phone app's engine (`guest_engines.py`): `/agent/<rest>` on the guest door, for the owner or a listed guest with sharing on, starts that login's own `jarvis serve` on this box (home under `PRONIS_GUEST_ENGINE_ROOT`, command `PRONIS_GUEST_ENGINE_COMMAND`, default the composition's `engine/.venv/bin/jarvis`) and streams the request to it with the door's bearer instead of the phone's credentials. The engine runs inside the composition's bwrap sandbox (`guest_confine.py`, over `machine/bench/sandbox.py`, found at `PRONIS_ROOT` or three levels above this checkout): its login folder is the only writable mount, its code and venv are read-only, no `~/.ssh`, vault, other login folder or `~/.config/pronis` exists inside, internet comes through pasta, and only the door's port is bridged out (the engine listens on `0.0.0.0` inside its own network namespace, which pasta forwards to this host's loopback only). A box without bwrap, or whose pasta is too old, starts no engine and answers 503 `unsafe_box`: "this box cannot run guest assistants safely: <reason>", never an unsandboxed engine. The engine reaches the door back as `/as/<key>/...`, a per-engine secret that stands for its login (header ignored, caps and queue as for any guest). An engine idle for `PRONIS_GUEST_ENGINE_IDLE_S` (1800) stops; at most `PRONIS_GUEST_ENGINES` (4) run, the least recently used idle one stopped to make room, else 503 `engines_busy`; a start is given `PRONIS_GUEST_ENGINE_START_S` (120) seconds. CORS answers only `tauri://localhost` and `http(s)://tauri.localhost`. The engine's `image_generate` tool posts to the door's `/v1/images/generations` through `[speech] api_base` (`TOOLS` names it; the door's `images` switch decides whether it works), saves the PNG in the engine's own `images/` folder and the app reads it back through `GET /agent/v1/images/<name>`.
- The owner's phone Talk (`/talk`, a WebSocket on the guest door): the phone app's owner build opens `wss://<door>/talk` to read and write the cockpit's own Talk thread. Only the owner may open it: a request with no Tailscale login, a login that is not the owner's (a guest never gets `/talk`) or an `Origin` outside `guest_engines.APP_ORIGINS` is refused before the socket is accepted, with close code 1008; a request with no `Origin` is allowed, as for `/agent`. The door then opens its own socket to surface (`PRONIS_SURFACE_URL`, default `ws://127.0.0.1:18700/`), sends the `phone` token as its first frame and relays frames both ways until one side closes. Frames from surface reach the phone unchanged. A frame from the phone is forwarded only when it is a JSON object whose `type` is one of `approval`, `chat`, `chat.regenerate` (an edited last question), `chat.stop`, `resync`, `talk.delete`, `talk.list`, `talk.new`, `talk.open`, or the app's Events and news page's `prospects.suggestions`, `prospects.answer`, `prospects.news` and `prospects.star`, which the prospects addon answers and a box without it refuses (`guests.TALK_KINDS`; surface itself keeps an approval from the phone to that one call, never an "always"); anything else is dropped silently, and a frame over 256 KiB closes the socket with 1009. The token is read from `~/.config/pronis/tokens/phone`, minted by `install.sh`, and never leaves the door; without it the phone's socket closes with 1011. Nothing logs a frame's content or the login, only that a phone connected and disconnected.
- A stop of context lets the door's requests in flight finish for up to `PRONIS_GUEST_DRAIN_S` (60) seconds, then cancels the rest; the owner's port waits only 5 s (`GRACE_S`, its `/v1/chat/reasoning` never ends). The door holds no stream that never ends, so an idle door stops at once. `pronis-context.service` sets `TimeoutStopSec=90`, which must stay above the drain.
- `POST /v1/remotes/<node>/load {"model": "box/<name>/<id>"}` (the `surface` principal only) starts that model on the node's box.

## Anneal-memory as a MemoryRegistry backend

`src/context/memory/` registers anneal-memory in OpenJarvis's `MemoryRegistry`, reached over MCP, under its own key `"anneal"` — **never** as `tools.storage.default_backend`. That registry's `MemoryBackend` ABC is a document-chunk store/retrieve; anneal is not a chunk store, so making it the default would push `jarvis memory index` chunks into episodes and compress vault text into identity on every wrap. `examples/memory.toml` is the shipped config: it also turns off OpenJarvis's own `FactStore` (`[memory] enabled = false`) and `context_from_memory`, so the only memory always loaded into a prompt is anneal's continuity file — sent once per session as this proxy's pinned `identity` section (`policy.py`, `POLICY.pinned`) — with everything else pulled on demand through the `record` / `recall` tools this backend wraps.

Which store it opens is `PRONIS_ANNEAL_MCP_COMMAND`, and that variable has no default: anneal keeps one store per `--db`, and left to itself it opens the one the owner's own editor usually has a server holding. Two servers on one SQLite file unlink each other's write-ahead log and both keep reporting success, so a deployment that has not named its store gets no anneal tier and a startup warning saying so. Pronis names `~/.local/state/pronis/anneal/memory.db` on `pronis-gateway.service`.

Every episode this backend writes is tagged with the source convention `openjarvis:<operator>` (`anneal_backend.tag_source`) unless the caller already gave it a namespaced one, so anneal's own wrap never mistakes machine-originated writes for something a human said or decided.

Two modules, split for safety: `anneal_backend.py` is inert on import (all OpenJarvis imports are deferred into function bodies) and holds the logic; `plugin.py` is the thin shim that `[plugins] modules` should actually name — importing _it_ is what launches anneal's MCP server and registers it. Tests exercise `anneal_backend.py` against a fake anneal MCP server (`tests/support/fake_mcp.py`, a real stdio JSON-RPC subprocess) and a fake `MemoryRegistry` (`tests/support/fake_openjarvis.py`); the owner's anneal store is never touched, started, or read. One test does drive the real `anneal-memory` binary against a store in `tmp_path`, and it is why the rest can be trusted — the fake had been answering a `retrieve_relevant` tool anneal does not have, and accepting a `record` without the `episode_type` it requires, so every test passed while the backend could not write a single episode (found 2026-09-08).

## Memoryfield, and `pronis-memory`

`memory/memoryfield.py` is the tier of agent-written pages: Markdown with frontmatter under `$PRONIS_MEMORYFIELD_ROOT/pages`, a disposable vector index (`index.sqlite3`), and staged JSON for every refused `external_untrusted` write. No root set, no tier.

**The embedder is llama.cpp by default (D.42).** `llamacpp_embedder()` posts to a second `llama-server` instance — `--embeddings`, its own GGUF, `http://127.0.0.1:18706` — installed by `machine/install/model-backend.sh` and run by `machine/boot/units/pronis-llama-embed.service`, so a fresh box needs no model runtime beyond the llama.cpp the composition already ships for chat. `ollama_embedder()` is still there for a box that runs Ollama for other reasons: `PRONIS_MEMORYFIELD_EMBED_BACKEND=ollama` picks it, `PRONIS_MEMORYFIELD_EMBED_MODEL` names the model and `PRONIS_LLAMACPP_EMBED_URL`/`PRONIS_OLLAMA_URL` move the endpoint. Two embedders put the same page at different coordinates, so the index records which one built it (`meta.embedder`, e.g. `llamacpp:nomic-embed-text`) and a mismatch re-embeds every page through the same self-healing path a stale index takes. The model's window (2048 tokens) is smaller than `PAGE_SOFT_CAP`, which is only a warning, so the index truncates what it sends to `EMBED_CHAR_BUDGET` (6000 bytes) — the page on disk keeps every byte. Without that a too-long page is written and then fails to index, and fails again at every later open, because the catch-up retries exactly the pages the index is missing.

**A page reaches a prompt only above a relevance floor.** The backend's `retrieve`, the path that feeds an engine turn's context, drops every page whose cosine to the question is under `MIN_SCORE` (0.60; `PRONIS_MEMORYFIELD_MIN_SCORE` overrides it). Without the floor, the nearest page was injected however far away it was. The value was measured on nomic-embed-text-v1.5: unrelated questions topped out at 0.524, on-topic ones started at 0.680. A different embedder needs it measured again. `memory_search` applies no floor, because the agent calling it sees each score.

With no embedder answering, `memory_read` still works — pages are plain files — and `memory_search`/`memory_write` report `memoryfield unavailable: no embedder answered at <url>` rather than a traceback.

**Pages sync across boxes; the index does not (D.35).** `PRONIS_MEMORYFIELD_ROOT` and the index location are separate settings, because they travel differently: pages are small, named-once Markdown files — a page's id is a hash of its own body, so two boxes writing different pages never collide — which is exactly the shape `.pronis-shared/` and `~/.claude/projects` already sync conflict-free. The index is a live SQLite file, and Syncthing cannot carry one of those without losing whatever sits in its `-wal`. `MemoryField.index_root` (env: `PRONIS_MEMORYFIELD_INDEX_ROOT`) names where `index.sqlite3` lives; unset, it needs no configuration and defaults to `memoryfield.DEFAULT_INDEX_ROOT` (`~/.local/state/pronis/memoryfield`), per box. A pages root outside the box's own checkout (a test, a worktree) gets its own index in `other-roots/` there, because opening a field makes its index match its pages and would otherwise empty the live one. This composition's own deployment sets `PRONIS_MEMORYFIELD_ROOT` to `.pronis-shared/memoryfield` in the repo (synced) and leaves the index setting at its default (not synced).

**A local page carries `host:` and `author:`**, the box's `os.uname().nodename` and username, set by `write()` unless a caller's `metadata` already names them: a page seeded from local repos or installed tools describes that box. **A shared page carries neither.** Its `author:` is the account the box pushes the shared repository as, read through `git credential fill` for the `origin` remote (prompts off, the token never leaves git's helper), and the page's commit is made under that name with a `users.noreply.github.com` address instead of the box's git identity; a box with no stored credential writes no `author:` and commits as its git identity (DECISIONS D.147). A hostname or login would otherwise name the box on every box that pulls the page.

**Learned pages cross instances through git (D.52).** A learned page is one without `generated_by:`: something measured, or a seam that turned out different from its docs. `MemoryField.shared_root` (env: `PRONIS_MEMORYFIELD_SHARED_ROOT`, default `memoryfield.DEFAULT_SHARED_ROOT`, `~/Documents/GitHub/pronis/memoryfield`) names a git checkout of the `memoryfield` repository on GitHub. With it set, a learned page is written to `<shared_root>/pages/`, and `write()`/`delete()` commit that one file, `pull --rebase`, and push. The rebase runs here rather than in `machine/sync/git_sync.py`, which never rebases, because several instances commit on `main` at once. Every commit adds or removes its own file, so replaying one instance's commits on top of another's cannot conflict. Generated pages describe one box (D.41) and stay under `PRONIS_MEMORYFIELD_ROOT`. The field reads, searches and heals both directories as one. If the checkout is not cloned yet, or a commit or push fails, the page stays on disk: the failure is logged, and the next write publishes whatever was left behind. Anyone who can push to the repository is trusted: their pages are read like the owner's.

**The owner can switch sharing off.** Shared memory is an addon of the composition (`memory` in its catalogue, on by default). While it is off (`pronis.addon_off`, asked on every use, so a gateway or agent session started on this release obeys at once), a learned page is written under `PRONIS_MEMORYFIELD_ROOT` like a generated one and the tool's answer says so, and the shared pages are neither searched nor read. Nothing is deleted: the shared pages keep their index rows, so switching back on embeds only the pages pulled meanwhile, and a page learned while it was off is never sent. It can still travel with that root between the owner's own boxes, or be lent to a guest, so the check for personal words stays on.

**anneal is off unless Dreaming is on.** `plugin.py` starts the anneal server only while the composition's `dreaming` addon, off by default, is switched on (`pronis.addon_on`, read once as the engine starts). Without it `MemoryRegistry` has no `anneal` key and the composite backend works over the tiers that are left.

**A shared page may not name its box or owner.** Before a learned page is written, `personal_mark()` reads its title, body and `source`; a match on the home path, the box's hostname or username (an OS default such as `ubuntu` excepted), or a line of the owner's list (`PRONIS_PRIVATE_WORDS`, default `~/.config/pronis/private-words.txt`, read on every write) raises `PersonalPageRefused` and writes nothing. `author:` is set by `write()` itself and is not checked. A generated page stays on its box and may name it. What belongs on a page is in pronis `docs/memory.md`; pronis `machine/proposals.py` `_personal` guards a shared skill the same way.

**The index self-heals, once, at open.** Opening a `MemoryField` diffs the page ids on disk against the ids the index already has and (re)embeds only the difference — never a full rebuild, so a peer box's steady trickle of synced pages, or an index that predates a pages-root move, gets caught up cheaply the next time this box's `pronis-memory` or the gateway restarts. An index that already matches costs one directory listing and one query, no embedding calls. A box that wants pages picked up without restarting anything runs `pronis-memory seed` (below), which opens the field the same way.

`pronis-memory` (`memory/mcp_server.py`) is the same field outside the engine:

| command | does |
| --- | --- |
| `pronis-memory seed` | rewrites every generated page: one per Claude Code skill (`skill_seed.py`), one per repo, nested repo, installed tool, `~/.claude/scripts` script and research shelf page (`code_seed.py`). Pages without a `generated_by` marker are never touched. |
| `pronis-memory write -` | reads one page as JSON on stdin (the arguments `memory_write` takes), writes it directly and prints `{"page_id": ...}`; a refusal prints `{"error": ...}` and exits 1. An approval in the evening review uses this, so it never becomes a proposal again. |
| `pronis-memory delete <page_id>` | removes one page, commits the removal and prints `{"deleted": ...}`; an unknown id prints an error and exits 1. A cancelled proposal uses this. |
| `pronis-memory serve` | a stdio MCP server with `memory_search` (previews), `memory_read` (one whole page; both take an optional `kind` of work, `code`, `research`, `reasoning`, `human` or `memory`, and then keep only the page's sections for it: a heading whose whole text is tags, such as `### Code`, marks the block under it, and an untagged block is for every kind, D.84) and `memory_write` (one page, `model_inferred` unless told otherwise, with a required `why` for the owner's review, refused when empty; a page's id hashes its content, so a corrected page names the one it supersedes in `replaces`, which is deleted once the new one is written). Every call is also recorded as a proposal in `$PRONIS_PROPOSALS_DIR` (default `.pronis-shared/proposals` in the composition root; `memory/proposals.py`, the format `machine/proposals.py` defines), so it shows in the owner's evening review: an ordinary page is written and recorded as applied, so the owner can cancel it, while a page whose category starts with `code/` is not written and waits as a pending proposal for approval (D.83). `PRONIS_MEMORY_TOOLS`, a comma-separated list of those names, narrows what the server lists and runs: the cockpit's `omp-door` launcher sets `memory_search,memory_read`, so its small model reads pages but writes none. Unset, all three. |

Every command reads `PRONIS_MEMORYFIELD_ROOT` and exits 2 without it. Any number of processes share the field safely: pages are files, and the index is one SQLite file on this box's own disk whose readers and writers wait for each other.

**One memory server for every session.** Each coding session starts its own `pronis-memory serve`, and opening the field in each held 23 MB a session. That process is now `memory/bridge.py`, about 8 MB: it sends each message to `POST /mcp` on this service, which opens the field for that one call and answers. It presents the `claude-code` token and its own memory settings. The session serves the message itself, as before, when this service is down, runs a release without the route, refuses the token, or is set to another field than the session is, as in a test or a worktree. So a session keeps its memory while this service restarts, at the old cost: its process keeps the field open until the session ends, and says why in its own log. The sandboxed `omp-door` tab has no token, so it always serves itself. A stop of this service waits for a page being written; systemd ends it after 90 s, which a hung network can reach. When the connection breaks after a message was sent, a search or a read is asked again, and a write is reported as possibly done rather than sent twice.
