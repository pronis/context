"""hai-context's own info lines reach its journal: the guest app's update checks
(docs/sharing.md promises them there), a model unloaded for the card, a search fallback.
uvicorn configures only its own loggers, so without this they went nowhere (2026-11-09)."""

from __future__ import annotations

import subprocess
import sys

SCRIPT = """
import logging
from pronis_context.__main__ import log_to_journal
log_to_journal()
logging.getLogger("pronis_context.guests").info("guest app check: marker")
logging.getLogger("httpx").info("third-party chatter")
"""


def test_an_info_line_of_hai_context_reaches_stderr_and_a_library_s_does_not():
    run = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True,
                         check=True)  # fmt: skip

    assert "guest app check: marker" in run.stderr
    assert "third-party chatter" not in run.stderr
