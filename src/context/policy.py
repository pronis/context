"""The policy table: which sections are pinned, what evicts first, when headlines fold.

This is the part nothing off the shelf carries (Blueprint §3, Gap). It stays one table:
every number the scroll acts on is here, and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass

IDENTITY = "identity"
TASK = "task"
RETRIEVED = "retrieved"
HISTORY = "history"
SECTIONS = (IDENTITY, TASK, RETRIEVED, HISTORY)


@dataclass(frozen=True)
class Policy:
    # Sections that never leave the window, whatever they cost.
    pinned: frozenset[str]
    # Section → share of the window. A section not listed here (history) gets what is left
    # under `evict_at` once the listed ones are counted.
    budgets: dict[str, float]
    # Sections drained oldest-first, in this order, until the scroll is back under budget.
    evict_order: tuple[str, ...]
    # Live share of the window above which eviction starts.
    evict_at: float
    # Loose headlines a scroll may carry; one more and they fold into a compaction marker.
    compact_after: int

    def evict_above(self, window: int) -> int:
        return int(window * self.evict_at)

    def budget_table(self, window: int) -> dict[str, int]:
        table = {section: int(window * share) for section, share in self.budgets.items()}
        table[HISTORY] = self.evict_above(window) - sum(table.values())
        return table

    def over_budget(self, totals: dict[str, int], window: int) -> list[str]:
        table = self.budget_table(window)
        over = [s for s in self.budgets if totals.get(s, 0) > table[s]]
        if sum(totals.values()) > self.evict_above(window):
            over.append("total")
        return over

    def breakdown(self, totals: dict[str, int], window: int) -> dict:
        """The per-section accounting (B3): what each section holds against what it is
        allowed, for a loud failure to name rather than just report "does not fit"."""
        table = self.budget_table(window)
        names = sorted(set(totals) | set(table))
        return {
            "window_tokens": window,
            "total_tokens": sum(totals.values()),
            "over_budget": self.over_budget(totals, window),
            "sections": {
                name: {"tokens": totals.get(name, 0), "budget": table.get(name, 0)}
                for name in names
            },
        }


POLICY = Policy(
    pinned=frozenset({IDENTITY, TASK}),
    budgets={IDENTITY: 0.10, TASK: 0.10, RETRIEVED: 0.15},
    evict_order=(RETRIEVED, HISTORY),
    evict_at=0.80,
    compact_after=4,
)


def section_of(message: dict) -> str:
    """A message names its section with `name`; otherwise its role decides."""
    name = message.get("name")
    if name in SECTIONS:
        return name
    role = message.get("role")
    if role == "system":
        return IDENTITY
    if role == "tool":
        return RETRIEVED
    return HISTORY
