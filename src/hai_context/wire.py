"""The `x-pronis-*` header and `pronis_*` JSON spellings, read beside older `x-hai-*` and `hai_*`.

A peer on an older commit still sends the old names, so every reader of a wire name goes through
here, new spelling first. Senders keep the old spelling until the shim release ends (plan 8.7).
"""


def header(headers, name: str, default: str = "") -> str:
    """The value of header `name` (spelled `x-hai-<x>`), or its `x-pronis-<x>` twin, which wins."""
    return headers.get(_new(name)) or headers.get(name) or default


def has_header(headers, name: str) -> bool:
    return _new(name) in headers or name in headers


def wire_field(row, name: str):
    """`row["pronis_<x>"]`, else `row["hai_<x>"]`; None when neither.

    `name` is the old spelling, `hai_<x>`.
    """
    value = row.get("pronis_" + name.removeprefix("hai_"))
    return row.get(name) if value is None else value


def _new(name: str) -> str:
    return "x-pronis-" + name[len("x-hai-"):] if name.startswith("x-hai-") else name
