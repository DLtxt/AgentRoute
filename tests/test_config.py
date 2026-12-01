"""Settings parsed from the environment: defaults, and values refused at startup.

A bad value fails when the gateway starts, naming the variable, rather than on
the first request that happens to need it.
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.tiers.base import TierName

ROUTING_VARS = (
    "CHEAP_TIER",
    "MAIN_TIER",
    "MEDIUM_CUTOFF",
    "HAIKU_EFFORT",
    "HAIKU_THINKING",
    "SONNET_EFFORT",
    "SONNET_THINKING",
    "MAX_TOKENS",
    "CACHE_TTL_LASTING_SECONDS",
    "CACHE_TTL_DATED_SECONDS",
)


@pytest.fixture
def env(monkeypatch):
    """A clean slate for the routing variables, whatever a local .env set."""
    for name in ROUTING_VARS:
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield monkeypatch
    get_settings.cache_clear()


def test_defaults(env):
    s = get_settings()
    assert (s.cheap_tier, s.main_tier) == (TierName.HAIKU, TierName.SONNET)
    assert s.medium_cutoff == 0.81
    assert (s.haiku_effort, s.sonnet_effort) == ("low", "low")
    assert (s.haiku_thinking, s.sonnet_thinking) == ("adaptive", "adaptive")
    # Thinking counts toward the cap, so it is above what a bare answer needs.
    assert s.max_tokens == 2048
    # Lasting answers are cached for 30 days, dated ones for 1.
    assert (s.cache_ttl_lasting_seconds, s.cache_ttl_dated_seconds) == (2_592_000, 86_400)


def test_values_are_read_case_insensitively(env):
    env.setenv("CHEAP_TIER", "Sonnet")
    env.setenv("HAIKU_EFFORT", "HIGH")
    env.setenv("MEDIUM_CUTOFF", "0.9")
    s = get_settings()
    assert s.cheap_tier is TierName.SONNET
    assert s.haiku_effort == "high"
    assert s.medium_cutoff == 0.9


def test_an_empty_value_means_the_default(env):
    env.setenv("MAIN_TIER", "")
    env.setenv("MEDIUM_CUTOFF", " ")
    s = get_settings()
    assert (s.main_tier, s.medium_cutoff) == (TierName.SONNET, 0.81)


def test_the_old_spelling_of_thinking_off_still_works(env):
    env.setenv("SONNET_THINKING", "disabled")
    assert get_settings().sonnet_thinking == "off"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("CHEAP_TIER", "opus"),
        ("MEDIUM_CUTOFF", "1.5"),
        ("MEDIUM_CUTOFF", "-0.1"),
        ("HAIKU_EFFORT", "extreme"),
        ("SONNET_THINKING", "sometimes"),
        ("CACHE_TTL_LASTING_SECONDS", "0"),
        ("CACHE_TTL_DATED_SECONDS", "-60"),
    ],
)
def test_bad_values_are_refused_naming_the_variable(env, name, value):
    env.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        get_settings()
