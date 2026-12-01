"""Configuration, sourced entirely from the environment.

Portability contract rules 1-3: no hardcoded hostnames, all config via
environment, secrets only via env vars. Nothing here assumes a working
directory; the one default path is anchored to the repository, not the cwd.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from app.embedding import DEFAULT_MODEL
from app.tiers.base import TierName

REPO_ROOT = Path(__file__).resolve().parents[1]

# Docker Compose reads .env natively, but host-run tools -- the calibration
# script, pytest -- do not, so a key sitting in .env was invisible to exactly
# the command that needs it most. Real environment variables still win:
# load_dotenv does not override what is already set, which keeps the
# container's injected config authoritative.
load_dotenv(REPO_ROOT / ".env", override=False)

EFFORTS = ("low", "medium", "high", "xhigh", "max")
THINKING_MODES = ("adaptive", "off")


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _positive_int(name: str, default: int) -> int:
    value = _int(name, default)
    if value <= 0:
        raise ValueError(f"{name} must be a positive number of seconds; got {value}")
    return value


def _choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = (os.getenv(name) or default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}; got {value!r}")
    return value


def _thinking(name: str) -> str:
    # "disabled" was this setting's old spelling, kept so an existing .env
    # still works. Each model is sent its own form of "off"; see AnthropicTier.
    raw = (os.getenv(name) or "adaptive").strip().lower()
    value = "off" if raw == "disabled" else raw
    if value not in THINKING_MODES:
        raise ValueError(f"{name} must be one of {', '.join(THINKING_MODES)}; got {raw!r}")
    return value


def _tier(name: str, default: TierName) -> TierName:
    raw = (os.getenv(name) or default.value).strip().lower()
    try:
        return TierName(raw)
    except ValueError:
        options = ", ".join(t.value for t in TierName)
        raise ValueError(f"{name} must be one of {options}; got {raw!r}") from None


@dataclass(frozen=True)
class Settings:
    redis_url: str
    ollama_url: str
    mock_tiers: bool
    cache_ttl_lasting_seconds: int
    cache_ttl_dated_seconds: int
    cache_schema_version: str
    log_level: str
    anthropic_api_key: str | None
    ollama_model: str
    ollama_timeout_seconds: float
    max_tokens: int
    haiku_effort: str
    haiku_thinking: str
    sonnet_effort: str
    sonnet_thinking: str
    gateway_api_keys: str
    rate_limit_per_minute: int
    cheap_tier: TierName
    main_tier: TierName
    medium_cutoff: float
    embedding_model: str
    embedding_cache_dir: str
    embedding_threads: int
    embedding_local_only: bool

    @property
    def mode(self) -> str:
        """Cache namespace. Keeps mock-mode responses out of the live keyspace."""
        return "mock" if self.mock_tiers else "live"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    medium_cutoff = _float("MEDIUM_CUTOFF", 0.81)
    if not 0.0 <= medium_cutoff <= 1.0:
        raise ValueError(f"MEDIUM_CUTOFF must be between 0 and 1; got {medium_cutoff}")
    return Settings(
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        mock_tiers=_bool("MOCK_TIERS", True),
        # How long a cached answer lives, by its freshness label. Live and
        # personal answers are never cached, so they have no setting.
        cache_ttl_lasting_seconds=_positive_int("CACHE_TTL_LASTING_SECONDS", 30 * 86_400),
        cache_ttl_dated_seconds=_positive_int("CACHE_TTL_DATED_SECONDS", 86_400),
        cache_schema_version=os.getenv("CACHE_SCHEMA_VERSION", "v1"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        ollama_timeout_seconds=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        # A cap, not a target: you are billed for what is generated, not for
        # this number. Thinking counts toward it as well as the answer, which
        # is why it is larger than a bare answer needs.
        max_tokens=_int("MAX_TOKENS", 2048),
        # How much each model thinks before answering. "low" suits short,
        # chat-style answers; "off" turns thinking off (high effort or below).
        haiku_effort=_choice("HAIKU_EFFORT", "low", EFFORTS),
        haiku_thinking=_thinking("HAIKU_THINKING"),
        sonnet_effort=_choice("SONNET_EFFORT", "low", EFFORTS),
        sonnet_thinking=_thinking("SONNET_THINKING"),
        # Comma-separated. Empty disables auth entirely (local dev only).
        gateway_api_keys=os.getenv("GATEWAY_API_KEYS", ""),
        rate_limit_per_minute=_int("RATE_LIMIT_PER_MINUTE", 120),
        # Which model answers each band: medium goes to the cheap one, low to
        # the main one.
        cheap_tier=_tier("CHEAP_TIER", TierName.HAIKU),
        main_tier=_tier("MAIN_TIER", TierName.SONNET),
        # A prompt at least this similar to one this caller asked before goes
        # to the cheap model. Measured with `python -m app.calibrate`: just
        # under the least similar rewording in the hand-labelled pairs.
        medium_cutoff=medium_cutoff,
        embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL),
        embedding_cache_dir=os.getenv(
            "EMBEDDING_CACHE_DIR", str(REPO_ROOT / "models" / "fastembed")
        ),
        # Threads per embedding. One keeps replicas from fighting over cores;
        # a prompt then takes about 10 ms.
        embedding_threads=_int("EMBEDDING_THREADS", 1),
        # True in the image, where the model is baked in: never reach out to
        # Hugging Face at startup, and fail fast if the model is missing.
        embedding_local_only=_bool("EMBEDDING_LOCAL_ONLY", False),
    )
