# Batch report — hai-context

One section per batch, written by the batch's closing verification task. Each section
records what landed, what was re-checked after every later commit, what is *not* verified,
and what only the owner can decide. `PROGRESS.md` is the per-task trail; this is the
per-batch reading of it.

## Batch 1 — context proxy through cloud escalation, plus anneal registration (2026-09-02)

Verified at `b75eeb7`, after every commit of the batch was in the tree.

### Gate

`./.conductor-check` closing line, unsandboxed equivalent:

```
168 passed in 0.90s
```

Run inside a conductor task's sandbox the script's own last line is
`FAIL: the gate left the tree dirty — ?? .bash_profile ?? .bashrc ?? .claude/`. Those paths
are not files: the sandbox bind-mounts `/dev/null` over denied paths, so `ls -la` shows them
as `crw-rw-rw- 1 nobody nogroup 1, 3` character devices and `git status` reports them as
untracked. `ruff check .` and the 168 tests both pass; conductor's own unsandboxed run of the
same script is the one whose dirty-tree line means anything.

### What landed

| Task | Commit | Observable re-run now | Result |
| --- | --- | --- | --- |
| B1 context proxy `:18701` | `f03cc23` | `pytest tests/test_config.py tests/test_proxy.py` | holds — `23 passed in 0.09s` |
| B2 scroll: verbatim turns, eviction by span, recall | `9843d70` | `pytest tests/test_context_api.py tests/test_scroll.py` | holds — `22 passed in 0.08s` |
| B3 policy: pinned blocks, section budgets, compaction + restore | `b1de572` | `pytest tests/test_policy.py tests/test_scroll.py` | holds — `21 passed in 0.11s` |
| B4 TokenJuice: stash over 2 KB, `⟦tj:hash⟧`, ranged retrieve | `48a1a12` | `pytest tests/test_tokenjuice.py tests/test_tokenjuice_api.py` | holds — `17 passed in 0.04s` |
| B5 KV-slot save/restore; R10 benchmark | `dd91635` | `pytest tests/test_slots.py`; `python scripts/r10_benchmark.py` | holds — `7 passed in 0.08s`; `R10 BENCHMARK PASSED.` |
| B6 pre-prune wired into recording; e2e chat-with-tools | `b552825` | `pytest tests/test_e2e_chat_with_tools.py tests/test_context_api.py` | holds — `12 passed in 0.09s` |
| B7 cloud escalation lane, fenced and ledgered | `9f68d07` | `pytest tests/test_cloud.py` | holds — `35 passed in 0.23s` |
| B8 egress descriptor + `local_only` privacy mode | `869dcc1` | `pytest tests/test_egress_descriptor.py` | holds — `18 passed in 0.07s` |
| B9 artifacts / tool-schema compaction / one compacted retry | `bb2b303` | `pytest tests/test_artifacts.py tests/test_context_retry.py tests/test_toolschemas.py` | holds — `24 passed in 0.04s` |
| W1 anneal-memory in `MemoryRegistry` | `15f5026` | `pytest tests/test_memory_anneal_backend.py` | holds — `11 passed in 0.19s` |

Nothing in the batch stopped holding under a later commit, so nothing needed fixing.

### R10 re-run, per section

`scripts/r10_benchmark.py` against a real `llama-server` (CPU build, Qwen3-0.6B-Q8_0,
`-c 16384 -np 1`), token counts from the server's own `/tokenize`:

```
== golden session ==
section      tokens   budget
history        6339     3687
identity        127      819
retrieved         0     1228
task             63      819
TOTAL          6529     8192  (window)
PASS: fits the window

== oversized session (must be rejected) ==
section      tokens   budget
history         320     3687
identity        127      819
retrieved         0     1228
task           6063      819
TOTAL          6510     8192  (window)
over budget: ['task']
PASS: correctly flagged over budget
```

Same 6529-token golden figure the B5 line quotes.

### Over-budget is reported, not enforced — correcting B5's PROGRESS line

**B5's `PROGRESS.md` line says the R10 benchmark proved "the loud-failure path fires". Read
as written that is wrong, and it will be read as settled fact later.** What the benchmark
proves is that `policy.over_budget()` *returns* the oversized section. It does not prove any
refusal:

- `policy.over_budget()` is called from exactly one place in `src/`: `app.py:236`, the session
  VIEW endpoint `GET /v1/context/sessions/{session}`. (`policy.py:55`, inside `breakdown()`, is
  the only other call site, and `breakdown()` is a reporting helper.)
- In the benchmark the oversized request is forwarded upstream and `response.raise_for_status()`
  passes; the script computes `over_budget` itself, afterwards, from `app.state.scroll`.
- Confirmed live: a 30-turn scripted session assembled past its budgets
  (`over_budget ['identity', 'retrieved']`, 316 live tokens against a 320 evict line) and every
  one of the 30 `POST /v1/chat/completions` calls still returned 200.

**The one thing that refuses an over-window assembly on the `/v1/chat/completions` path is
B9's retry, and it is upstream-driven, not budget-driven.** The enforcing line is
`src/hai_context/app.py:602`:

```python
                status_code=422,
```

reached only after `is_context_length_error(response.status_code, first_body)`
(`app.py:521`) matched the *upstream's own* rejection, one compacted retry was sent, and
`is_context_length_error` matched again (`app.py:552`). The 422 body carries
`policy.breakdown(...)`, which is where `over_budget` shows up — as the explanation of an
upstream refusal, never as the cause of a local one.

So, plainly: **nothing in this repo refuses to send an over-window assembly.** The proxy
assembles, reports, and forwards; the model server is what says no, and B9 turns that no into
one compacted retry and then a loud 422 with the per-section breakdown.

### Integration across the batch

`scripts/batch1_integration.py` — one scripted long session, in one process against the
in-process fake upstream (a task's sandbox cannot reach a server started outside its own call
— `hai-os/RULES.md`), 400-token window, `/tokenize` on. Closing line `INTEGRATION PASSED`:

- **B1** — no token → 401, wrong token → 401, 30 authorised turns all 200, 32 exchanges
  recorded verbatim.
- **B2** — 12 eviction spans cut from one session.
- **B3** — compaction marker `id 2` folded the loose headlines; `identity` and `task` stayed
  live throughout.
- **B4** — 10 of 10 retrieved turns pre-pruned to a `⟦tj:…⟧` marker; the stash came back whole
  (200, 5642 bytes) and by byte range (206, 20 bytes).
- **B7/B8** — one `X-HAI-Escalate: reason` request: model sent was our pinned
  `anthropic/claude-opus-4.1`, not the caller's `qwen3`; the `texting:whatsapp` turn and the
  `vault:private` turn were absent from the cloud body; the planted key was `[redacted:…]`; the
  descriptor `{"service": "openrouter.ai", "model_selection": "pinned", "data_kinds":
  ["history","identity","retrieved","task"], "risk": "high"}` was on the ledger before the send
  and live on `GET /v1/cloud/egress` as `event: egress`; the answering model was written back
  to the same row as `match`; one ledger row `status=sent … redactions=1`.
- **W1** — the fake anneal MCP server (a real stdio JSON-RPC subprocess) registered through
  `hai_context.memory.anneal_backend.register`, `MemoryRegistry.keys() == ('anneal',)`, the
  write tagged `openjarvis:continuity`, and the continuity text it returned went into the same
  proxied session as `{"role": "system", "name": "identity", …}` — still live in the `identity`
  section after 12 evictions and a compaction.

### What stays unverified

- **The real anneal-memory server has never been started by this code.** Every W1 test drives
  `tests/support/fake_mcp.py`; the real store, db and `serve` are deliberately never touched.
  `plugin.py`'s `HAI_ANNEAL_MCP_COMMAND` launch is untested against the real binary.
- **The real OpenJarvis `MemoryRegistry` has never seen this backend.** `tests/support/
  fake_openjarvis.py` mirrors `MemoryBackend`/`RetrievalResult`/`MemoryRegistry` read from the
  EvolveJarvis worktree; a signature drift there would not fail here.
- **No real cloud call has ever left.** `openrouter.ai` is answered in-process by the fake
  upstream with a fake key; pricing, `usage` shape and the real model-id strings in
  `DEFAULT_ROUTES` are unconfirmed against the live API.
- **The proxy does not trim what physically crosses to the upstream on eviction.** R10 checks
  the *assembled and tracked* context (`scroll.section_tokens` after eviction) against the
  window; the raw prompt the caller sends is forwarded as-is, which is why the benchmark runs
  its server at `-c 16384` for an 8192-token window.
- **KV-slot save/restore is correct only at `-np 1`** (`slots.py`'s session→slot mapping); no
  test covers a multi-slot server.
- **No long-running deployment.** Everything is in-process ASGI; the service has never been run
  as a real listener on `:18701` under systemd, and `systemd-creds` key reading is tested only
  through `CREDENTIALS_DIRECTORY` pointed at a temp dir.

### What later batches may rely on

- `POST /v1/chat/completions` on `:18701`, OpenAI-compatible, streaming, shared-local-token
  gated — a core integrates by pointing its engine `base_url` here and changes nothing else.
- `X-HAI-Escalate: <purpose>` (+ `X-HAI-Escalate-Reason`, `X-HAI-Task`) is the whole escalation
  contract this port carries. R4 owns the verdict; this lane is transport, a pinned model table
  and a budget. Purposes today: `reason`, `code`, `long-context`, `cheap`, and `auto` only
  behind `HAI_CLOUD_ALLOW_AUTO=1`.
- The egress fence is `ScrollStore.retrieve(exclude_provenance=…)` — no default, on purpose.
  Anything that assembles a cloud-bound body goes through it. A turn carrying
  `"provenance": "texting:…"` or `"vault:private"` never leaves.
- A message names its section with `name` (`identity`, `task`, `retrieved`, `history`) and its
  origin with `provenance`; `identity` and `task` are pinned and never evicted. This is how the
  anneal continuity block is loaded, and how any other always-on block should be.
- `GET /v1/cloud/egress` (SSE) and `GET /v1/cloud/ledger` are the cockpit's two reads.
- `HAI_CONTEXT_LOCAL_ONLY=1` refuses to *construct* a non-local upstream, so a private box
  fails at boot rather than at request time.

### Decisions only the owner can take

1. **Should an over-budget assembly be refused locally, or stay reported-only?** Today the
   proxy forwards it and lets the model server refuse (see above). Enforcing locally would make
   `policy.over_budget()` load-bearing on the chat path and would start rejecting requests that
   currently succeed against a server with a bigger window than `HAI_CONTEXT_WINDOW`.
2. **Should the proxy trim the outgoing prompt to match what it evicted?** Right now eviction
   governs what the scroll tracks, not what crosses the wire. Making them the same thing changes
   the caller's own body, which is a visible behaviour change for any core.
3. **Real anneal, real OpenJarvis, real OpenRouter — the first live run of each is his.** Each
   needs a credential, a real store, or a real installed package, all of which a task is barred
   from touching.
4. **The pinned model table and the daily/per-task caps** (`cloud.py: DEFAULT_ROUTES`,
   `DEFAULT_PER_DAY_USD`, `DEFAULT_PER_TASK_USD`) are placeholders chosen by a task; what he is
   willing to spend, and on which models, is his call.
