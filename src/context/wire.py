"""The `x-pronis-*` header and `pronis_*` JSON spellings, read beside the older `x-hai-*`, `hai_*`.

A peer on an older commit still sends the old names, so every reader of a wire name goes through
here, new spelling first. Senders write the new spelling;
the old one is read until the shim release ends (plan 8.7).
"""


def header(headers, name: str, default: str = "") -> str:
    """The value of header `name`, spelled `x-pronis-<x>` or `x-hai-<x>`: the new one wins."""
    new, old = _pair(name)
    return headers.get(new) or headers.get(old) or default


def has_header(headers, name: str) -> bool:
    return any(spelling in headers for spelling in _pair(name))


def wire_field(row, name: str):
    """`row["pronis_<x>"]`, else `row["hai_<x>"]`; None when neither.

    `name` is the old spelling, `hai_<x>`."""
    value = row.get("pronis_" + name.removeprefix("hai_"))
    return row.get(name) if value is None else value


def _pair(name: str) -> tuple[str, str]:
    """`name` as (`x-pronis-<x>`, `x-hai-<x>`); a name with neither prefix is both."""
    for prefix in ("x-hai-", "x-pronis-"):
        if name.lower().startswith(prefix):
            tail = name[len(prefix):].lower()
            return "x-pronis-" + tail, "x-hai-" + tail
    return name, name


def both(name: str, value: str) -> dict[str, str]:
    """`name` in both spellings, for a hop to another person's box that may read only the old one.

    Used where a missed header changes the answer (strict model, background priority).
    """
    new, old = _pair(name)
    return {new: value, old: value}
