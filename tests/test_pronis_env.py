"""Every `HAI_X` reader also takes `PRONIS_X`, the new name first (rename plan F2, readers step)."""

import re
from pathlib import Path

import pytest

from context import pronis
from context.config import Config

ROOT = Path(__file__).resolve().parent.parent
RAW_READERS = re.compile(
    r"""environ\.get\(\s*(?:"HAI_|\w+_ENV\b)"""  # os.environ.get("HAI_X") or a *_ENV constant
    r"""|environ\[\s*"HAI_\w+"\](?!\s*=[^=])|getenv\(\s*"HAI_"""
    r"""|\benv\.get\(\s*(?:"HAI_|\w+_ENV\b)|\benv\[\s*(?:"HAI_\w+"|\w+_ENV)\](?!\s*=[^=])"""
    r"""|"HAI_[A-Z_]+"\s+in\s+(?:os\.)?(?:environ|env)\b|\b\w+_ENV\s+in\s+(?:os\.)?(?:environ|env)\b"""
)


def test_no_raw_hai_reader_is_left() -> None:
    files = [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").rglob("*.py")]
    files = [f for f in files if f.name != "pronis.py"]
    assert len(files) > 20
    found = [
        f"{f.relative_to(ROOT)}:{n}: {line.strip()}"
        for f in files
        for n, line in enumerate(f.read_text().splitlines(), 1)
        if RAW_READERS.search(line)
    ]
    assert not found, "read through context.pronis.env / env_in:\n" + "\n".join(found)


def test_env_prefers_new_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAI_X", "old")
    assert pronis.env("HAI_X") == "old"
    monkeypatch.setenv("PRONIS_X", "")
    assert pronis.env("HAI_X", "d") == ""
    monkeypatch.delenv("HAI_X")
    monkeypatch.delenv("PRONIS_X")
    assert pronis.env("HAI_X", "d") == "d"
    assert pronis.env_in({"PRONIS_X": "n", "HAI_X": "o"}, "HAI_X") == "n"
    assert pronis.env_in({}, "HAI_X", "d") == "d"


def test_only_pronis_name_reaches_config(tmp_path: Path) -> None:
    (tmp_path / "tokens").mkdir()  # a box's token store; a runner has none at ~/.config/hai
    (tmp_path / "tokens" / "gateway").write_text("g", encoding="utf-8")
    cfg = Config.from_env({"PRONIS_TOKEN_DIR": str(tmp_path / "tokens"),
                           "PRONIS_CONTEXT_DB": str(tmp_path / "db"),
                           "PRONIS_GUEST_DRAIN_S": "7", "PRONIS_CLOUD_MODEL_LONG_CONTEXT": "m/x",
                           "PRONIS_CLOUD_PASSTHROUGH": "a/b", "PRONIS_CONTEXT_LOCAL_ONLY": "1"})
    assert cfg.door_drain_s == 7
    assert cfg.tokens == {"gateway": "g"}
    assert cfg.cloud.passthrough == ("a/b",)
    assert cfg.privacy.local_only
    assert any(r.model == "m/x" for r in cfg.cloud.routes)


def test_only_pronis_name_reaches_os_environ_readers(monkeypatch: pytest.MonkeyPatch,
                                                     tmp_path: Path) -> None:
    from context import boxes, modeltier

    monkeypatch.delenv("HAI_BOXES_FILE", raising=False)
    monkeypatch.setenv("PRONIS_BOXES_FILE", str(tmp_path / "boxes.json"))
    assert boxes.boxes_path() == tmp_path / "boxes.json"
    monkeypatch.setenv("PRONIS_CAPABILITIES_FILE", str(tmp_path / "caps.json"))
    assert modeltier.capabilities_path() == tmp_path / "caps.json"
