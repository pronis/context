"""A variable is read by its `PRONIS_` name alone; `HAI_X` no longer answers."""

from pathlib import Path

import pytest

from context import pronis
from context.config import Config


def test_env_reads_the_name_it_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAI_X", "old")
    monkeypatch.delenv("PRONIS_X", raising=False)
    assert pronis.env("PRONIS_X", "d") == "d"  # the old spelling is no longer a fallback
    monkeypatch.setenv("PRONIS_X", "")
    assert pronis.env("PRONIS_X", "d") == ""
    assert pronis.env_in({"HAI_X": "o"}, "PRONIS_X", "d") == "d"
    assert pronis.env_in({"PRONIS_X": "n", "HAI_X": "o"}, "PRONIS_X") == "n"


def test_only_pronis_name_reaches_config(tmp_path: Path) -> None:
    (tmp_path / "tokens").mkdir()  # a box's token store; a runner has no token store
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

    monkeypatch.delenv("PRONIS_BOXES_FILE", raising=False)
    monkeypatch.setenv("PRONIS_BOXES_FILE", str(tmp_path / "boxes.json"))
    assert boxes.boxes_path() == tmp_path / "boxes.json"
    monkeypatch.setenv("PRONIS_CAPABILITIES_FILE", str(tmp_path / "caps.json"))
    assert modeltier.capabilities_path() == tmp_path / "caps.json"
