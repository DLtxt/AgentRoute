"""Tier response shape, cost arithmetic, and what each model is sent.

The Anthropic tests use a fake client that records the request instead of
sending it, so they check the request each model's API requires -- which
differs between Haiku 5.5 and Sonnet 5.5 -- without a key or a network call.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from anthropic import APIConnectionError, RateLimitError

from app.freshness import Freshness, split_label
from app.tiers.anthropic_tier import FALLBACK_BETA, MODEL_IDS, AnthropicTier
from app.tiers.base import (
    PRICING,
    MockTier,
    TierName,
    TierRefused,
    TierUpstreamError,
    estimate_cost,
    mock_freshness,
)

# --- prices ------------------------------------------------------------------


def test_model_ids_carry_no_date_suffix():
    assert MODEL_IDS[TierName.HAIKU] == "claude-haiku-5-5"
    assert MODEL_IDS[TierName.SONNET] == "claude-sonnet-5-5"


def test_local_tier_is_free():
    assert PRICING[TierName.LOCAL] == (0.0, 0.0)
    assert estimate_cost(TierName.LOCAL, 10_000, 10_000) == 0.0


def test_cost_uses_published_per_million_rates():
    # Sonnet 5.5: $2 in / $10 out per 1M tokens.
    assert estimate_cost(TierName.SONNET, 1_000_000, 0) == pytest.approx(2.0)
    assert estimate_cost(TierName.SONNET, 0, 1_000_000) == pytest.approx(10.0)
    # Haiku 5.5: $0.10 in / $0.50 out, for prompts up to 100K tokens.
    assert estimate_cost(TierName.HAIKU, 50_000, 0) == pytest.approx(0.005)
    assert estimate_cost(TierName.HAIKU, 0, 1_000_000) == pytest.approx(0.50)


def test_haiku_bills_a_long_prompt_at_the_higher_rate_card():
    # Past 100K prompt tokens the whole request moves to $0.50 / $2.50.
    assert estimate_cost(TierName.HAIKU, 100_000, 0) == pytest.approx(0.01)
    assert estimate_cost(TierName.HAIKU, 100_001, 1_000) == pytest.approx(
        (100_001 * 0.50 + 1_000 * 2.50) / 1_000_000
    )


def test_sonnet_has_one_rate_card():
    assert estimate_cost(TierName.SONNET, 200_000, 0) == pytest.approx(0.4)


def test_sonnet_costs_more_than_haiku_for_identical_usage():
    assert estimate_cost(TierName.SONNET, 1000, 1000) > estimate_cost(TierName.HAIKU, 1000, 1000)


# --- mock tier -----------------------------------------------------------------


async def test_mock_tier_reports_itself_as_mocked():
    response = await MockTier(TierName.HAIKU, latency_ms=0).complete("hello")
    assert response.mocked is True
    assert response.tier is TierName.HAIKU
    assert response.input_tokens > 0 and response.output_tokens > 0
    assert response.text.startswith("[mock:haiku]")


async def test_mock_tier_accepts_every_reuse_offer():
    response = await MockTier(TierName.HAIKU, latency_ms=0).complete(
        "question", system="offer", reuse_word="REUSE"
    )
    assert response.text == "REUSE"


async def test_mock_tier_labels_its_answer_when_asked():
    tier = MockTier(TierName.SONNET, latency_ms=0)
    plain = await tier.complete("Who wrote Emma?")
    labelled = await tier.complete("Who wrote Emma?", label_freshness=True)
    assert split_label(plain.text)[1] is None
    assert split_label(labelled.text) == (plain.text, Freshness.LASTING)


async def test_mock_tier_reuse_reply_carries_no_label():
    response = await MockTier(TierName.HAIKU, latency_ms=0).complete(
        "question", reuse_word="REUSE", label_freshness=True
    )
    assert response.text == "REUSE"


@pytest.mark.parametrize(
    ("prompt", "label"),
    [
        ("What's the weather in Paris right now?", Freshness.LIVE),
        ("Is the market open today?", Freshness.LIVE),
        ("What's the balance on my account?", Freshness.PERSONAL),
        ("What is the latest version of Python?", Freshness.DATED),
        ("Convert 5 miles to kilometers.", Freshness.LASTING),
        ("How do I cancel my Netflix subscription?", Freshness.LASTING),
    ],
)
def test_mock_label_imitates_a_models_judgment_from_keywords(prompt, label):
    assert mock_freshness(prompt) is label


async def test_mock_tier_counts_the_system_prompt_as_input():
    bare = await MockTier(TierName.HAIKU, latency_ms=0).complete("question")
    framed = await MockTier(TierName.HAIKU, latency_ms=0).complete("question", system="x" * 400)
    assert framed.input_tokens == bare.input_tokens + 100


# --- Anthropic tier --------------------------------------------------------------


def message(*blocks, stop_reason="end_turn", model=None, input_tokens=12, output_tokens=7):
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop_reason,
        stop_details=None,
        model=model,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def text(value: str):
    return SimpleNamespace(type="text", text=value)


class Recorder:
    def __init__(self, reply=None, error: Exception | None = None) -> None:
        self.reply = reply if reply is not None else message(text("hi"))
        self.error = error
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.reply


class FakeClient:
    """Stands in for AsyncAnthropic: records which namespace each call used."""

    def __init__(self, reply=None, error: Exception | None = None) -> None:
        self.messages = Recorder(reply, error)
        self.beta = SimpleNamespace(messages=Recorder(reply, error))


def tier(name: TierName, client: FakeClient, **kwargs) -> AnthropicTier:
    return AnthropicTier(name, client, **kwargs)  # type: ignore[arg-type]


async def test_haiku_request():
    client = FakeClient()
    await tier(TierName.HAIKU, client, max_tokens=900).complete("hello", system="be brief")
    [sent] = client.messages.calls
    assert sent == {
        "model": "claude-haiku-5-5",
        "max_tokens": 900,
        "messages": [{"role": "user", "content": "hello"}],
        "output_config": {"effort": "low"},
        "system": "be brief",
    }
    assert client.beta.messages.calls == []


async def test_sonnet_opts_into_server_side_fallback_through_the_beta_namespace():
    client = FakeClient()
    await tier(TierName.SONNET, client).complete("hello")
    [sent] = client.beta.messages.calls
    assert sent["model"] == "claude-sonnet-5-5"
    assert sent["betas"] == [FALLBACK_BETA]
    assert sent["fallbacks"] == "default"
    assert "system" not in sent
    assert client.messages.calls == []


async def test_adaptive_thinking_is_the_default_and_sends_no_thinking_field():
    client = FakeClient()
    await tier(TierName.HAIKU, client).complete("hello")
    assert "thinking" not in client.messages.calls[0]


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (TierName.HAIKU, {"type": "disabled"}),
        # Sonnet 5.5 rejects "disabled" with a 400.
        (TierName.SONNET, {"type": "between_tools"}),
    ],
)
async def test_each_model_is_sent_its_own_form_of_thinking_off(name, expected):
    client = FakeClient()
    await tier(name, client, thinking="off", effort="high").complete("hello")
    sent = (client.beta.messages.calls or client.messages.calls)[0]
    assert sent["thinking"] == expected
    assert sent["output_config"] == {"effort": "high"}


@pytest.mark.parametrize("effort", ["xhigh", "max"])
def test_thinking_off_above_high_effort_is_refused_up_front(effort):
    with pytest.raises(ValueError, match="thinking off"):
        tier(TierName.HAIKU, FakeClient(), thinking="off", effort=effort)


def test_unknown_settings_are_refused_up_front():
    with pytest.raises(ValueError, match="effort"):
        tier(TierName.HAIKU, FakeClient(), effort="extreme")
    with pytest.raises(ValueError, match="thinking"):
        tier(TierName.HAIKU, FakeClient(), thinking="disabled")


async def test_the_answer_is_the_text_blocks_only():
    reply = message(
        SimpleNamespace(type="thinking", thinking="let me think"),
        text("Paris"),
        text(" is the capital."),
    )
    result = await tier(TierName.HAIKU, FakeClient(reply)).complete("capital of France?")
    assert result.text == "Paris is the capital."
    assert (result.input_tokens, result.output_tokens) == (12, 7)
    assert result.cost_usd == pytest.approx(estimate_cost(TierName.HAIKU, 12, 7))
    assert result.mocked is False and result.truncated is False


async def test_hitting_max_tokens_is_reported_as_truncated():
    reply = message(text("Paris is"), stop_reason="max_tokens")
    result = await tier(TierName.HAIKU, FakeClient(reply)).complete("capital of France?")
    assert result.truncated is True


async def test_a_refusal_raises_rather_than_returning_empty_text():
    reply = message(stop_reason="refusal")
    with pytest.raises(TierRefused, match="declined"):
        await tier(TierName.HAIKU, FakeClient(reply)).complete("something")


async def test_the_model_that_answered_is_recorded():
    # After a server-side fallback the response names the substitute model.
    reply = message(text("ok"), model="claude-sonnet-5")
    result = await tier(TierName.SONNET, FakeClient(reply)).complete("hello")
    assert result.model == "claude-sonnet-5"


REQUEST = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.mark.parametrize(
    "error",
    [
        APIConnectionError(request=REQUEST),
        RateLimitError("slow down", response=httpx.Response(429, request=REQUEST), body=None),
    ],
)
async def test_api_failures_become_upstream_errors(error):
    with pytest.raises(TierUpstreamError):
        await tier(TierName.HAIKU, FakeClient(error=error)).complete("hello")
