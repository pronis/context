"""Runtime configuration, all of it from the environment or one secret file."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from context import pronis
from context.auth import GATEWAY
from context.cloud import CloudConfig
from context.egress import Privacy
from context.guest_confine import pronis_root
from context.memory.proposals import shared_folder
from context.tokenjuice import FLOOR_BYTES

DEFAULT_PORT = 18701
# The guest door (guests.py): always loopback, so the Tailscale-User-Login header it trusts can
# only come from `tailscale serve` or a process on this box.
DEFAULT_GUEST_PORT = 18710
# What a guest's sandboxed engine and research reach (guests.confined_door): `/as/<key>` only.
DEFAULT_CONFINED_PORT = 18719
DEFAULT_GOOGLE_SECRET_FILE = "~/.config/pronis/web/google-client-secret"
DEFAULT_WEB_DEVICES_FILE = "~/.local/state/pronis/web-devices.json"
DEFAULT_DOOR_DRAIN_S = 60.0
# Not 8080: that's the conventional llama.cpp port, and a backend listening there gets
# picked up by jarvis serve's engine auto-discovery under the same model id this proxy
# advertises, which silently bypasses the proxy instead of routing through it.
DEFAULT_UPSTREAM = "http://127.0.0.1:18703"
DEFAULT_TOKEN_FILE = "~/.config/pronis/token"
# One file per principal: `tokens/gateway`, `tokens/surface`, ... The directory is
# what makes a caller nameable; the single file above is the pre-migration shape and
# stays readable so a box that has not re-run install.sh keeps working (see read_tokens).
DEFAULT_TOKEN_DIR = "~/.config/pronis/tokens"
# The key the local llama-server units ask of every caller (root `machine/boot/llama-key.sh`
# mints it). Never under tokens/: every file there names a principal of this proxy.
DEFAULT_BACKEND_KEY_FILE = "~/.config/pronis/credentials/llama"
DEFAULT_DB = "~/.local/share/pronis/context/transcripts.sqlite3"
DEFAULT_GUEST_UPDATES = "~/.local/share/pronis/context/guest-updates"
DEFAULT_GUEST_REVIEWS = "~/.local/share/pronis/context/guest-reviews.sqlite3"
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


def shared_spend_dir() -> Path:
    """Where the owner's boxes tell each other what they spent (`ledger.Ledger`)."""
    return shared_folder(pronis_root()) / "spend"


class ConfigError(RuntimeError):
    """The sidecar cannot start with the configuration it was given."""


@dataclass(frozen=True)
class Config:
    upstream: str
    # principal name -> that caller's own secret. Authorization reads the name.
    tokens: Mapping[str, str]
    db_path: Path
    # None keeps this box's cloud spend to itself (`shared_spend_dir`).
    spend_dir: Path | None = None
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    guest_port: int = DEFAULT_GUEST_PORT
    confined_port: int = DEFAULT_CONFINED_PORT
    # The guest door for a browser behind oauth2-proxy (guests.web_door, D.209): its loopback
    # port, 0 for none, and the site's origin (`https://<domain>`), which its page calls from.
    web_port: int = 0
    web_origin: str = ""
    # What Caddy adds as `X-Door-Secret` on every request it forwards; the web listener refuses
    # a request without it, and every request while it is empty. Never in a repr or a log.
    web_door_secret: str = field(default="", repr=False)
    # Google from the site (D.209 chunk 6): the web client's id, which web.sh writes in web.env,
    # and the file holding its secret, read at each token call and never held: a friend's
    # engine gets the id and a stand-in, and the door adds the secret on the way to Google.
    web_google_client_id: str = ""
    web_google_secret_file: str = ""
    # What one friend may hold of the shared Google client: sign-ins open at once, and token
    # calls (refreshes and code exchanges) through the door per hour.
    web_google_sign_ins_per_login: int = 8
    web_google_token_calls_per_hour: int = 60
    # The app's device tokens (D.212): the file holding their hashes (`~` expanded when read),
    # how many one login keeps (the least recently used goes first) and the days unused after
    # which a token stops working.
    web_devices_file: str = DEFAULT_WEB_DEVICES_FILE
    web_devices_per_login: int = 5
    web_device_idle_days: int = 30
    web_device_max_days: int = 90
    web_app_body_seconds: float = 10.0
    # Seconds `OwnLane` waits for another box's door to say how busy it is before it keeps
    # today's order for that pick.
    own_load_s: float = 1.0
    # Seconds a stop lets a guest's chat in flight finish before cutting it
    # (pronis-context.service's
    # TimeoutStopSec must stay above it); the owner's own server waits only GRACE_S.
    door_drain_s: float = DEFAULT_DOOR_DRAIN_S
    # llama-server's own address behind the socket-activated `upstream`, which loads the model
    # on any connection. The guest door asks it only when this port answers, so a friend's
    # listing never wakes a model unloaded until needed; "" asks the upstream every time.
    llama_backend: str = ""
    # The host's SearXNG, which the door lends guests through `GET /v1/search`; "" offers none.
    searxng: str = ""
    # Pages a lent research reads per pass (an extended run makes up to 4 passes); each page is
    # one model call, so this trades depth for wall clock. 3 read too little for the owner.
    research_sources: int = 6
    # The folder the door serves the guest app's updates from (`GET /updates/<file>`): the
    # owner's signed installer and its `latest.json`. "" serves none.
    guest_updates: str = ""
    # The guests' anonymous reviews (reviews.py); "" keeps the file beside `db_path`.
    guest_reviews: str = ""
    # The phone app's engines, one per guest login (guest_engines.py): the command that serves
    # one ("" is the composition checkout's `jarvis`), the folder holding each login's home, how
    # long a start may take, how long an engine idles before it stops, and how many run at once.
    guest_engine_command: str = ""
    guest_engine_root: str = ""
    guest_engine_start_s: float = 120.0
    guest_engine_idle_s: float = 1800.0
    guest_engines_max: int = 4
    # The main engine, for the memory of the owner's phone engine (guests.py).
    openjarvis_url: str = "http://127.0.0.1:8000"
    # Speech the box lane lends (boxes.py): which box, its voice model and voice, and the model
    # that transcribes. tiiny: Kokoro-82M runs off the NPU and has French; Qwen3-ASR came with it.
    speech_box: str = "tiiny"
    speech_model: str = "hexgrad/Kokoro-82M"
    speech_voice: str = "ff_siwis"
    # Images (`POST /v1/images/generations`) are made on this box only, never in the cloud.
    image_box: str = "tiiny"
    image_model: str = "Tongyi-MAI/Z-Image-Turbo"
    # Draws a request that carries pictures (`images`); "" takes none. tiiny: reads up to ten.
    image_edit_model: str = "Qwen/Qwen-Image-2.1"
    # Videos (`POST /v1/videos/generations`) are made on this box only; a job is given up on
    # after `video_timeout_s` and its progress asked for every `video_poll_s`.
    video_box: str = "tiiny"
    # "" is the video model installed on the box, read from its catalogue; a name wins.
    video_model: str = ""
    video_timeout_s: float = 900.0
    video_poll_s: float = 3.0
    # Composes the music a silent video gets once it is made, while the box has it; "" adds none.
    # Music that takes longer than `video_music_timeout_s` is left out.
    video_music_model: str = "ACE-Step/AceStep-XL-Turbo"
    video_music_timeout_s: float = 300.0
    # A poll that fails (no answer, a 5xx) is asked again, up to this many in a row, before the
    # job is given up on.
    video_poll_tries: int = 3
    # How long the listing's `media` block for one box is reused before the box is asked again.
    video_media_cache_s: float = 15.0
    # A first or last picture of a video, decoded: at most this many bytes each.
    video_image_max_bytes: int = 10 * 1024 * 1024
    # ... and at most this many pixels on a side, read from the header (a decompression bomb).
    video_image_max_side: int = 8192
    transcribe_model: str = "Qwen/Qwen3-ASR-1.7B"
    # Where a clip is transcribed: `gpu` (the pronis-whisper worker on this card, `gpu_speech.py`),
    # or anything else for `speech_box` alone. `speech_box` is also the fallback when `gpu`
    # fails; a machine without the worker sets PRONIS_TRANSCRIBE_BOX=box.
    transcribe_box: str = "gpu"
    speech_gpu_url: str = "http://127.0.0.1:18714"
    whisper_model: str = "large-v3-turbo"
    # MiB the card needs free for `whisper_model`; 0 takes the table in `gpu_speech.py`.
    whisper_need_mib: int = 0
    # Seconds a leased worker stays on the card after its last clip (`gpu_speech.py`); 0 stops it
    # after each clip.
    whisper_keep_s: float = 30.0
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
    # Tool schemas compact (B2) only once a request is past this share of the window:
    # below it they cross whole, so the prompt prefix llama-server caches stays the same
    # from one step to the next (D.112).
    tool_compact_share: float = 0.5
    # surface's AG-UI socket, which the door's `/talk` relays the owner's phone to.
    surface_url: str = "ws://127.0.0.1:18700/"

    def __post_init__(self) -> None:
        if not 0.0 <= self.tool_compact_share <= 1.0:
            raise ConfigError(
                f"PRONIS_TOOL_COMPACT_SHARE={self.tool_compact_share!r} is not between 0 and 1"
            )
        if self.doubleshot_when not in DOUBLESHOT_WHEN_VALUES:
            raise ConfigError(
                f"PRONIS_DOUBLESHOT_WHEN={self.doubleshot_when!r} is not one of"
                f" {DOUBLESHOT_WHEN_VALUES}"
            )
        if self.instruction_tier not in INSTRUCTION_TIER_VALUES:
            raise ConfigError(
                f"PRONIS_INSTRUCTION_TIER={self.instruction_tier!r} is not one of"
                f" {INSTRUCTION_TIER_VALUES}"
            )
        unknown = self.concept_sources - set(KNOWN_CONCEPT_SOURCES)
        if unknown:
            raise ConfigError(
                f"PRONIS_CONCEPT_SOURCES names unknown source(s) {sorted(unknown)}, known:"
                f" {KNOWN_CONCEPT_SOURCES}"
            )
        if self.web_port and not self.web_origin.startswith("https://"):
            raise ConfigError(
                f"PRONIS_WEB_PORT={self.web_port} needs PRONIS_WEB_ORIGIN=https://<domain>,"
                f" got {self.web_origin!r}"
            )

    @property
    def google_on(self) -> bool:
        """Friends on the site may connect Google: the site is on and has a Google client."""
        return bool(self.web_port and self.web_origin and self.web_google_client_id)

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Config:
        env = os.environ if env is None else env
        token_file = Path(pronis.env_in(env, "PRONIS_TOKEN_FILE", DEFAULT_TOKEN_FILE)).expanduser()
        token_dir = Path(pronis.env_in(env, "PRONIS_TOKEN_DIR", DEFAULT_TOKEN_DIR)).expanduser()
        db_path = Path(pronis.env_in(env, "PRONIS_CONTEXT_DB", DEFAULT_DB)).expanduser()
        return cls(
            upstream=pronis.env_in(env, "PRONIS_CONTEXT_UPSTREAM", DEFAULT_UPSTREAM).rstrip("/"),
            tokens=read_tokens(token_dir, token_file),
            db_path=db_path,
            spend_dir=shared_spend_dir(),
            host=pronis.env_in(env, "PRONIS_CONTEXT_HOST", "127.0.0.1"),
            port=int(pronis.env_in(env, "PRONIS_CONTEXT_PORT", DEFAULT_PORT)),
            guest_port=int(pronis.env_in(env, "PRONIS_GUEST_PORT", DEFAULT_GUEST_PORT)),
            confined_port=int(pronis.env_in(env, "PRONIS_CONFINED_PORT", DEFAULT_CONFINED_PORT)),
            own_load_s=float(pronis.env_in(env, "PRONIS_OWN_LOAD_S", "1.0")),
            web_port=int(pronis.env_in(env, "PRONIS_WEB_PORT", "0")),
            web_origin=pronis.env_in(env, "PRONIS_WEB_ORIGIN", "").rstrip("/"),
            web_door_secret=pronis.env_in(env, "PRONIS_WEB_DOOR_SECRET", "").strip(),
            web_google_client_id=pronis.env_in(env, "WEB_GOOGLE_CLIENT_ID", "").strip(),
            web_google_secret_file=pronis.env_in(env, "PRONIS_WEB_GOOGLE_SECRET_FILE",
                                                 DEFAULT_GOOGLE_SECRET_FILE),  # fmt: skip
            web_google_sign_ins_per_login=int(pronis.env_in(env, "PRONIS_WEB_GOOGLE_SIGN_INS",
                                                            "8")),  # fmt: skip
            web_google_token_calls_per_hour=int(pronis.env_in(
                env, "PRONIS_WEB_GOOGLE_TOKEN_CALLS_PER_HOUR", "60")),  # fmt: skip
            web_devices_file=pronis.env_in(env, "PRONIS_WEB_DEVICES_FILE",
                                           DEFAULT_WEB_DEVICES_FILE),  # fmt: skip
            web_devices_per_login=max(1, int(pronis.env_in(env, "PRONIS_WEB_DEVICES_PER_LOGIN",
                                                           "5"))),  # fmt: skip
            web_device_idle_days=max(1, int(pronis.env_in(env, "PRONIS_WEB_DEVICE_IDLE_DAYS",
                                                          "30"))),  # fmt: skip
            web_device_max_days=max(1, int(pronis.env_in(env, "PRONIS_WEB_DEVICE_MAX_DAYS",
                                                         "90"))),  # fmt: skip
            web_app_body_seconds=max(0.1, float(pronis.env_in(env, "PRONIS_WEB_APP_BODY_SECONDS",
                                                              "10"))),  # fmt: skip
            door_drain_s=float(pronis.env_in(env, "PRONIS_GUEST_DRAIN_S", DEFAULT_DOOR_DRAIN_S)),
            llama_backend=pronis.env_in(env, "PRONIS_LLAMA_BACKEND", "127.0.0.1:18713"),
            searxng=pronis.env_in(env, "PRONIS_SEARXNG_URL", "http://127.0.0.1:18711").rstrip("/"),
            research_sources=int(pronis.env_in(env, "PRONIS_GUEST_RESEARCH_SOURCES", "6")),
            guest_updates=str(
                Path(pronis.env_in(env, "PRONIS_GUEST_UPDATES", DEFAULT_GUEST_UPDATES)).expanduser()
            ),
            guest_reviews=str(
                Path(pronis.env_in(env, "PRONIS_GUEST_REVIEWS", DEFAULT_GUEST_REVIEWS)).expanduser()
            ),
            guest_engine_command=pronis.env_in(env, "PRONIS_GUEST_ENGINE_COMMAND", ""),
            guest_engine_root=pronis.env_in(env, "PRONIS_GUEST_ENGINE_ROOT", ""),
            guest_engine_start_s=float(pronis.env_in(env, "PRONIS_GUEST_ENGINE_START_S", "120")),
            guest_engine_idle_s=float(pronis.env_in(env, "PRONIS_GUEST_ENGINE_IDLE_S", "1800")),
            guest_engines_max=int(pronis.env_in(env, "PRONIS_GUEST_ENGINES", "4")),
            openjarvis_url=pronis.env_in(env, "PRONIS_OPENJARVIS_URL",
                                         "http://127.0.0.1:8000").rstrip("/"),
            speech_box=pronis.env_in(env, "PRONIS_SPEECH_BOX", "tiiny"),
            speech_model=pronis.env_in(env, "PRONIS_SPEECH_MODEL", "hexgrad/Kokoro-82M"),
            speech_voice=pronis.env_in(env, "PRONIS_SPEECH_VOICE", "ff_siwis"),
            image_box=pronis.env_in(env, "PRONIS_IMAGE_BOX", "tiiny"),
            image_model=pronis.env_in(env, "PRONIS_IMAGE_MODEL", "Tongyi-MAI/Z-Image-Turbo"),
            image_edit_model=pronis.env_in(env, "PRONIS_IMAGE_EDIT_MODEL", "Qwen/Qwen-Image-2.1"),
            video_box=pronis.env_in(env, "PRONIS_VIDEO_BOX", "tiiny"),
            video_model=pronis.env_in(env, "PRONIS_VIDEO_MODEL", ""),
            video_timeout_s=float(pronis.env_in(env, "PRONIS_VIDEO_TIMEOUT_S", "900")),
            video_poll_s=float(pronis.env_in(env, "PRONIS_VIDEO_POLL_S", "3")),
            video_music_model=pronis.env_in(
                env, "PRONIS_VIDEO_MUSIC_MODEL", "ACE-Step/AceStep-XL-Turbo"),
            video_music_timeout_s=float(pronis.env_in(env, "PRONIS_VIDEO_MUSIC_TIMEOUT_S", "300")),
            video_poll_tries=int(pronis.env_in(env, "PRONIS_VIDEO_POLL_TRIES", "3")),
            video_media_cache_s=float(pronis.env_in(env, "PRONIS_VIDEO_MEDIA_CACHE_S", "15")),
            video_image_max_bytes=int(pronis.env_in(
                env, "PRONIS_VIDEO_IMAGE_MAX_BYTES", str(10 * 1024 * 1024))),
            video_image_max_side=int(pronis.env_in(env, "PRONIS_VIDEO_IMAGE_MAX_SIDE", "8192")),
            transcribe_model=pronis.env_in(env, "PRONIS_TRANSCRIBE_MODEL", "Qwen/Qwen3-ASR-1.7B"),
            transcribe_box=pronis.env_in(env, "PRONIS_TRANSCRIBE_BOX", "gpu"),
            speech_gpu_url=pronis.env_in(env, "PRONIS_SPEECH_GPU_URL", "http://127.0.0.1:18714").rstrip("/"),
            whisper_model=pronis.env_in(env, "PRONIS_WHISPER_MODEL", "large-v3-turbo"),
            whisper_need_mib=int(pronis.env_in(env, "PRONIS_WHISPER_NEED_MIB", "0")),
            whisper_keep_s=float(pronis.env_in(env, "PRONIS_WHISPER_KEEP_S", "30")),
            window_tokens=int(pronis.env_in(env, "PRONIS_CONTEXT_WINDOW", DEFAULT_WINDOW_TOKENS)),
            slot_parallel=int(pronis.env_in(env, "PRONIS_CONTEXT_SLOT_PARALLEL", "1")),
            artifact_floor_bytes=int(
                pronis.env_in(env, "PRONIS_CONTEXT_ARTIFACT_FLOOR", str(FLOOR_BYTES))
            ),
            cloud=CloudConfig.from_env(env),
            privacy=Privacy.from_env(env),
            doubleshot_when=pronis.env_in(env, "PRONIS_DOUBLESHOT_WHEN", DOUBLESHOT_OFF),
            instruction_tier=pronis.env_in(env, "PRONIS_INSTRUCTION_TIER", INSTRUCTION_TIER_OFF),
            concept_sources=frozenset(
                s.strip()
                for s in pronis.env_in(env, "PRONIS_CONCEPT_SOURCES", "").split(",")
                if s.strip()
            ),
            tool_compact_share=float(pronis.env_in(env, "PRONIS_TOOL_COMPACT_SHARE", "0.5")),
            surface_url=pronis.env_in(env, "PRONIS_SURFACE_URL", "ws://127.0.0.1:18700/"),
        )


def read_tokens(token_dir: Path, legacy_file: Path) -> dict[str, str]:
    """The token store: principal name -> that principal's own secret.

    `token_dir` holds one file per principal, named after it. A box that has not
    re-run `install.sh` has no such directory, only the pre-migration shared file —
    that secret is loaded as `gateway`, which is the authority every holder of that
    file already has today, so nothing breaks on the next restart.
    """
    tokens: dict[str, str] = {}
    if token_dir.is_dir():
        for path in sorted(token_dir.iterdir()):
            if not path.is_file():
                continue
            try:
                secret = path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise ConfigError(f"token for principal {path.name!r} unreadable: {exc}") from exc
            if secret:
                tokens[path.name] = secret
    if tokens:
        return tokens
    return {GATEWAY: read_token(legacy_file)}


def token_for(tokens: Mapping[str, str], principal: str) -> str:
    """The secret this caller presents. Before migration the store holds only the one
    shared secret, and every caller presents it — exactly today's behaviour."""
    if principal in tokens:
        return tokens[principal]
    if set(tokens) == {GATEWAY}:
        return tokens[GATEWAY]
    raise ConfigError(f"no token for principal {principal!r} in the token store")


def backend_key(env: Mapping[str, str] | None = None) -> str:
    """The upstream llama-server's key, or "" when none is minted (a backend that asks none).

    Read per call, so a key minted after this process started is picked up without a restart.
    """
    env = os.environ if env is None else env
    path = Path(pronis.env_in(env, "PRONIS_LLAMA_KEY_FILE", DEFAULT_BACKEND_KEY_FILE)).expanduser()
    try:
        return path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return ""


def read_token(path: Path) -> str:
    """Spec 2 rule 5: one shared local secret, in one file, never in a flag or an env var."""
    try:
        token = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ConfigError(f"shared local token unreadable at {path}: {exc}") from exc
    if not token:
        raise ConfigError(f"shared local token file {path} is empty")
    return token


def reviews_path(config: Config) -> Path:
    return Path(config.guest_reviews) if config.guest_reviews \
        else config.db_path.with_name("guest-reviews.sqlite3")  # fmt: skip
