# Progress

- 2026-09-02 context | context proxy :18701 — OpenAI-compatible, token-gated, verbatim transcripts | done | Streaming pass-through proxy with shared-local-token auth and SQLite transcripts; 23 tests green against an in-process fake upstream. | f03cc23
- 2026-09-02 context | QwenPaw-Scroll: verbatim turns, eviction by span, recall | done | Turns kept verbatim in SQLite FTS5 under a derived session key, evicted by sequence span at 80% of the window leaving one headline, expanded back by /v1/context/spans/{id}; 44 tests green. | 9843d70
- 2026-09-02 context | policy layer: pinned blocks, section budgets, visible compaction + restore | done | One-table policy (pinned identity/task, per-section shares, retrieved-before-history eviction, fold at 4 loose headlines) with a visible compaction marker that keeps and restores its history; 54 tests green. | b1de572
