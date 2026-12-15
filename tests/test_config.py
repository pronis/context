"""The shared local token comes from a file, and its absence is fatal, not silent."""

from __future__ import annotations

import pytest

from context.config import DEFAULT_PORT, Config, ConfigError, read_token


def test_token_is_read_from_its_file(tmp_path):
    (tmp_path / "token").write_text("s3cret\n")

    assert read_token(tmp_path / "token") == "s3cret"


@pytest.mark.parametrize("contents", ["", "   \n"])
def test_empty_token_file_is_refused(tmp_path, contents):
    (tmp_path / "token").write_text(contents)

    with pytest.raises(ConfigError):
        read_token(tmp_path / "token")


def test_missing_token_file_is_refused(tmp_path):
    with pytest.raises(ConfigError):
        read_token(tmp_path / "absent")


def test_env_defaults_to_the_context_port(tmp_path):
    (tmp_path / "token").write_text("s3cret")

    config = Config.from_env(
        {
            "PRONIS_TOKEN_FILE": str(tmp_path / "token"),
            # Without this the box's own ~/.config/pronis/tokens/ answers and the
            # legacy single-file path under test never runs.
            "PRONIS_TOKEN_DIR": str(tmp_path / "tokens"),
            "PRONIS_CONTEXT_DB": str(tmp_path / "db"),
        }
    )

    assert (config.port, config.host) == (DEFAULT_PORT, "127.0.0.1")
    assert config.tokens == {"gateway": "s3cret"}


@pytest.mark.parametrize("share", [-0.1, 1.5])
def test_a_tool_compact_share_outside_zero_to_one_is_refused(tmp_path, share):
    with pytest.raises(ConfigError):
        Config(upstream="http://u", tokens={}, db_path=tmp_path / "db", tool_compact_share=share)


def test_the_door_drain_defaults_to_a_minute_and_reads_the_environment(tmp_path):
    base = {"PRONIS_TOKEN_FILE": str(tmp_path / "t"), "PRONIS_TOKEN_DIR": str(tmp_path / "d")}
    (tmp_path / "t").write_text("x")
    assert Config.from_env(base).door_drain_s == 60
    assert Config.from_env({**base, "PRONIS_GUEST_DRAIN_S": "7"}).door_drain_s == 7
