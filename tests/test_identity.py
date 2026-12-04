"""The constitution reaching a lane that has no agent loop to carry one."""

from __future__ import annotations

import pytest

from pronis_context.identity import (
    AUDIENCES,
    IDENTITY,
    identity_text,
    inject_identity,
    resolve_audience,
)

OWNER_SOUL = "# SOUL.md\n\n## What you are running on\n\nMemory is five stores.\n"
UNKNOWN_SOUL = "# SOUL.md\n\n## Voice\n\nCalm and plain.\n"


@pytest.fixture
def root(tmp_path):
    for audience, text in (("owner", OWNER_SOUL), ("unknown", UNKNOWN_SOUL)):
        (tmp_path / audience).mkdir()
        (tmp_path / audience / "SOUL.md").write_text(text)
    return tmp_path


def test_no_header_means_no_injection():
    """The agent loop already carries its persona from the builder; a caller
    that sends no audience keeps today's behaviour exactly."""
    assert resolve_audience(None, "gateway") is None
    assert resolve_audience("", "gateway") is None


def test_an_unauthenticated_caller_gets_unknown_whatever_it_claims():
    """SOUL's own rule: the tier is fixed at ingest by the security layer,
    never by what the message claims."""
    assert resolve_audience("owner", None) == "unknown"


def test_a_name_that_is_not_an_audience_falls_to_unknown():
    assert resolve_audience("root", "gateway") == "unknown"
    assert resolve_audience("../../etc", "gateway") == "unknown"


def test_a_known_principal_gets_the_audience_it_named():
    for audience in AUDIENCES:
        assert resolve_audience(audience.upper(), "gateway") == audience


def test_a_traversing_audience_reaches_no_file(root, tmp_path):
    """The allowlist check is the containment check — it runs before the name
    is ever joined to a path."""
    (tmp_path.parent / "escaped.md").write_text("secret")
    assert identity_text("../../etc/passwd", root) == ""
    assert identity_text("owner/../unknown", root) == ""


def test_the_block_is_marked_so_the_window_pins_and_tiers_it(root):
    out = inject_identity([{"role": "user", "content": "hi"}], "owner", root)

    assert out[0]["role"] == "system"
    assert out[0]["name"] == IDENTITY, "an unmarked block is neither pinned nor tiered"
    assert "Memory is five stores" in out[0]["content"]
    assert out[1] == {"role": "user", "content": "hi"}


def test_an_audience_gets_its_own_constitution_and_not_anothers(root):
    unknown = inject_identity([{"role": "user", "content": "hi"}], "unknown", root)
    assert "Memory is five stores" not in unknown[0]["content"]
    assert "Calm and plain" in unknown[0]["content"]


def test_a_caller_that_already_carries_identity_is_not_doubled(root):
    messages = [{"role": "system", "name": IDENTITY, "content": "mine"},
                {"role": "user", "content": "hi"}]
    assert inject_identity(messages, "owner", root) is messages


def test_an_uncomposed_box_answers_as_it_does_today(root, tmp_path):
    """A missing constitution must not fail the request it was meant to govern."""
    messages = [{"role": "user", "content": "hi"}]
    assert inject_identity(messages, "judge", root) is messages
    assert inject_identity(messages, "owner", tmp_path / "nothing-here") is messages


def test_nothing_is_injected_into_an_empty_request(root):
    assert inject_identity([], "owner", root) == []
    assert inject_identity(None, "owner", root) is None


def test_a_kind_reads_its_own_folder_and_nothing_else_becomes_a_path(tmp_path):
    from pronis_context.identity import identity_text

    (tmp_path / "owner" / "code").mkdir(parents=True)
    (tmp_path / "owner" / "SOUL.md").write_text("whole")
    (tmp_path / "owner" / "code" / "SOUL.md").write_text("for code")
    (tmp_path / "secret.md").write_text("outside")

    assert identity_text("owner", tmp_path, "code") == "for code"
    assert identity_text("owner", tmp_path, None) == "whole"
    # An unlisted kind is the whole persona, never a folder name.
    assert identity_text("owner", tmp_path, "../secret.md") == "whole"
    assert identity_text("owner", tmp_path, "poetry") == "whole"
