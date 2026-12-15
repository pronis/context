"""The system's display name, read once from `<the composition root>/NAME`.

context sits at `<the composition root>/context/`, so the file is three levels above this module.
"""

from pathlib import Path

_FILE = Path(__file__).resolve().parents[3] / "NAME"

NAME = _FILE.read_text(encoding="utf-8").strip()
if not NAME:
    raise RuntimeError(f"{_FILE} is empty: it holds the system's display name")
