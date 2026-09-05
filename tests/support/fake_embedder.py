"""A deterministic stand-in for `nomic-embed-text`, in this process.

HARD RULE for the memory/ test suite (as in fake_mcp.py): no real embedding
service is contacted. A task's sandbox could not reach a locally running Ollama
anyway — each Bash call gets its own network namespace — so the memoryfield
tests embed with the hashed bag-of-words below. It is not a semantic model, but
it is a real vector space: shared vocabulary pulls the cosine up, disjoint
vocabulary pushes it down, which is all the retrieval path under test needs.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

DIM = 64


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def embed(texts: Sequence[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * DIM
        for token in _tokens(text):
            bucket = int(hashlib.sha256(token.encode()).hexdigest(), 16) % DIM
            vector[bucket] += 1.0
        vectors.append(vector)
    return vectors
