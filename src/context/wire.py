"""The one hop that still writes an `x-hai-*` header: a call to another person's door.

A friend's box that has not updated yet reads only the old spelling, and where a missed header
changes the answer it silently serves another model or queues the call in front. Every other
reader and sender uses `x-pronis-*` and `pronis_*` alone.
"""


def both(name: str, value: str) -> dict[str, str]:
    """`x-pronis-<x>` and `x-hai-<x>` set to `value`, for a hop to a friend's box.

    Used where a missed header changes the answer (strict model, background priority).
    """
    return {name: value, "x-hai-" + name.removeprefix("x-pronis-"): value}
