"""Wiring that lets anneal-memory sit in OpenJarvis's MemoryRegistry.

See `anneal_backend.py` for the registrable backend (safe to import without
OpenJarvis installed) and `plugin.py` for the activation shim OpenJarvis's own
`[plugins] modules` list should name.

`memoryfield.py` is the fourth tier beside it — agent-written Markdown pages
with a disposable vector index, registered under the key `"memoryfield"`.
"""
