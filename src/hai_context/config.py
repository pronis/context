"""Runtime configuration, all of it from the environment or one secret file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from hai_context.cloud import CloudConfig
from hai_context.egress import Privacy
from hai_context.tokenjuice import FLOOR_BYTES

DEFAULT_PORT = 18701
# Not 8080: that's the conventional llama.cpp port, and a backend listening there gets
# picked up by jarvis serve's engine auto-discovery under the same model id this proxy
# advertises, which silently bypasses the proxy instead of routing through it.
DEFAULT_UPSTREAM = "http://127.0.0.1:18703"
DEFAULT_TOKEN_FILE = "~/.config/hai/token"
DEFAULT_DB = "~/.local/share/hai/context/transcripts.sqlite3"
# The context the upstream model serves; eviction starts at 80% of it (scroll.EVICT_AT).
DEFAULT_WINDOW_TOKENS = 8192
# refine.py's seam applied to the OUTGOING prompt instead of an evicted span's headline —
# opt-in and off by default because it edits caller intent, unlike eviction-condensation.
DOUBLESHOT_OFF = "off"
DOUBLESHOT_FIRST_TURN = "first-turn"
DOUBLESHOT_EVERY_TURN = "every-turn"
DOUBLESHOT_WHEN_VALUES = (DOUBLESHOT_OFF, DOUBLESHOT_FIRST_TURN, DOUBLESHOT_EVERY_TURN)
# instructions.py's tier swap: off by default because, like the double shot, it edits
# what the caller marked as an instruction block rather than merely evicting.
INSTRUCTION_TIER_OFF = "off"
INSTRUCTION_TIER_ON = "on"
INSTRUCTION_TIER_VALUES = (INSTRUCTION_TIER_OFF, INSTRUCTION_TIER_ON)
# concepts.py's composition seam: which independent evidence sources may add a
# concept that is not yet resident in the request. Empty (default) touches nothing,
# reproducing today's behaviour byte for byte, like every other opt-in rewrite here.
CONCEPT_LEXICAL = "lexical"
KNOWN_CONCEPT_SOURCES = (CONCEPT_LEXICAL,)


class ConfigError(RuntimeError):
    """The sidecar cannot start with the configuration it was given."""


@dataclass(frozen=True)
class Config:
    upstream: str
    token: str
    db_path: Path
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    window_tokens: int = DEFAULT_WINDOW_TOKENS
    # llama-server slots serving this session; correct only at -np 1 (slots.py).
    slot_parallel: int = 1
    # Below this many bytes, an artifact (B1: a tool result stashed outside the window)
    # costs more to stash than to leave inline. Defaults to TokenJuice's own floor.
    artifact_floor_bytes: int = FLOOR_BYTES
    # The escalation upstream. Unconfigured (no key) is the normal state: the box is local.
    cloud: CloudConfig = CloudConfig()
    # Privacy mode: with local_only on, no non-local upstream may even be constructed.
    privacy: Privacy = Privacy()
    # WHEN the outgoing-prompt "double shot" fires: off (default), first-turn, every-turn.
    doubleshot_when: str = DOUBLESHOT_OFF
    # Whether instruction blocks render at the model's resolved detail tier: off (default,
    # byte-identical to today) or on.
    instruction_tier: str = INSTRUCTION_TIER_OFF
    # Which concept-composition sources are enabled, by name (concepts.py). Empty by
    # default: composition never runs, so it never touches the forwarded body.
    concept_sources: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.doubleshot_when not in DOUBLESHOT_WHEN_VALUES:
            raise ConfigError(
                f"HAI_DOUBLESHOT_WHEN={self.doubleshot_when!r} is not one of"
                f" {DOUBLESHOT_WHEN_VALUES}"
            )
        if self.instruction_tier not in INSTRUCTION_TIER_VALUES:
            raise ConfigError(
                f"HAI_INSTRUCTION_TIER={self.instruction_tier!r} is not one of"
                f" {INSTRUCTION_TIER_VALUES}"
            )
        unknown = self.concept_sources - set(KNOWN_CONCEPT_SOURCES)
        if unknown:
            raise ConfigError(
                f"HAI_CONCEPT_SOURCES names unknown source(s) {sorted(unknown)}, known:"
                f" {KNOWN_CONCEPT_SOURCES}"
            )

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Config:
        env = os.environ if env is None else env
        token_file = Path(env.get("HAI_TOKEN_FILE", DEFAULT_TOKEN_FILE)).expanduser()
        db_path = Path(env.get("HAI_CONTEXT_DB", DEFAULT_DB)).expanduser()
        return cls(
            upstream=env.get("HAI_CONTEXT_UPSTREAM", DEFAULT_UPSTREAM).rstrip("/"),
            token=read_token(token_file),
            db_path=db_path,
            host=env.get("HAI_CONTEXT_HOST", "127.0.0.1"),
            port=int(env.get("HAI_CONTEXT_PORT", DEFAULT_PORT)),
            window_tokens=int(env.get("HAI_CONTEXT_WINDOW", DEFAULT_WINDOW_TOKENS)),
            slot_parallel=int(env.get("HAI_CONTEXT_SLOT_PARALLEL", "1")),
            artifact_floor_bytes=int(env.get("HAI_CONTEXT_ARTIFACT_FLOOR", str(FLOOR_BYTES))),
            cloud=CloudConfig.from_env(env),
            privacy=Privacy.from_env(env),
            doubleshot_when=env.get("HAI_DOUBLESHOT_WHEN", DOUBLESHOT_OFF),
            instruction_tier=env.get("HAI_INSTRUCTION_TIER", INSTRUCTION_TIER_OFF),
            concept_sources=frozenset(
                s.strip() for s in env.get("HAI_CONCEPT_SOURCES", "").split(",") if s.strip()
            ),
        )


def read_token(path: Path) -> str:
    """Spec 2 rule 5: one shared local secret, in one file, never in a flag or an env var."""
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"shared local token unreadable at {path}: {exc}") from exc
    if not token:
        raise ConfigError(f"shared local token file {path} is empty")
    return token
