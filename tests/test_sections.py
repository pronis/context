"""The tag-heading parser, and its parity with the composer it restates (D.84)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from pronis_context.memory import sections

COMPOSE = Path(__file__).resolve().parents[2] / "machine" / "alignment" / "compose.py"

PAGE = """# A skill

Shared intro.

## Use

### Code

Run `tool --fix`.

### Research

Cite the upstream docs.

## Notes

### Code, Owner

The owner's own path.

```sh
## not a heading
```

## Only research

### Research

Nothing for code here.
"""

CASES = [
    PAGE,
    "## A\n\n### Trusted\n\nfor the circle\n\n#### Code\n\ncode only\n\n### Owner\n\nmine\n",
    "no headings at all\n",
    "## Step 1\n\nplain\n\n## Memory, Human\n\nboth kinds\n",
]


def test_a_kind_keeps_its_own_and_the_untagged_sections_only():
    code = sections.select(PAGE, "code")
    assert "Run `tool --fix`." in code and "Shared intro." in code
    assert "Cite the upstream docs." not in code
    assert "### Code" not in code, "a tag heading never ships"
    assert "## Only research" not in code, "a heading whose body was withheld goes with it"
    assert "## not a heading" in code, "fenced code is copied, not parsed"


def test_no_kind_is_the_whole_page_less_its_tag_headings():
    whole = sections.select(PAGE)
    assert "Run `tool --fix`." in whole and "Nothing for code here." in whole
    assert "### Research" not in whole


def test_a_reader_tag_fences_out_everyone_else():
    assert "The owner's own path." not in sections.select(PAGE, "code", "trusted")


def test_a_kind_outside_the_list_is_refused():
    assert sections.kind_of(" Code ") == "code"
    assert sections.kind_of("") is None
    with pytest.raises(ValueError):
        sections.kind_of("../owner")


@pytest.mark.skipif(not COMPOSE.is_file(), reason="not inside the hai-os composition")
@pytest.mark.parametrize("text", CASES)
@pytest.mark.parametrize("kind", [None, *sections.KINDS])
@pytest.mark.parametrize("audience", ["owner", "trusted", "unknown"])
def test_the_restated_parser_answers_exactly_as_the_composer_does(text, kind, audience):
    compose = sys.modules.get("compose_under_test")
    if compose is None:
        spec = importlib.util.spec_from_file_location("compose_under_test", COMPOSE)
        compose = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = compose  # a dataclass resolves its module by name
        spec.loader.exec_module(compose)
    assert compose.TAGS == sections.TAGS
    assert sections.select(text, kind, audience) == compose.select(text, kind, audience)
