# hai-context

HAI OS context manager: an OpenAI-compatible proxy sidecar (`:18701`) between the core and the model server — verbatim transcripts, scroll store with reversible eviction, token-budget assembly, visible compaction, tool-output pre-prune, llama.cpp KV-slot control. Any core points its engine `base_url` here; that is the whole integration.

Part of HAI OS — OpenJarvis (fork: EvolveJarvis) is the core; this is a sidecar. Build-week rules: `nexus/docs/week/RULES.md`.
