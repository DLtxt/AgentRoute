"""Request and response schemas for the gateway."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.freshness import Freshness
from app.routing import Band
from app.tiers.base import TierName


class QueryRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    # Capabilities the caller needs. Checked against the answering model's
    # manifest before dispatch; an empty list is the plain-generation case.
    capabilities: list[str] = Field(default_factory=lambda: ["text_generation"])


class QueryResponse(BaseModel):
    request_id: str
    response: str
    # high: asked before word for word. medium: similar to something asked
    # before. low: new, or too long to compare.
    band: Band
    # The model that wrote `response`. For a cached answer, the model that
    # wrote it originally.
    tier: TierName
    # The model this request called last; null when the answer came straight
    # from the cache.
    called_tier: TierName | None
    # True when `response` is a cached answer: an exact repeat, or a similar
    # prompt's answer the cheap model judged to fit.
    cached: bool
    # True when the cheap model judged a similar prompt's answer to fit.
    reused: bool
    # Cosine similarity to the most similar cached prompt, when one was found.
    similarity: float | None
    # How long `response` stays correct, as labelled by the model that wrote
    # it: lasting or dated (cached), live or personal (never cached). Null
    # when the model gave no label; such an answer is not cached either.
    freshness: Freshness | None
    reason: str
    latency_ms: float
    # Summed over this request's model calls; zero when no model was called.
    input_tokens: int
    output_tokens: int
    cost_usd: float
    # What sending this request to the main model alone would have cost: the
    # actual cost when the main model answered, an estimate otherwise. The
    # estimate leaves out thinking, so it errs low. Summed over requests, it
    # is the baseline cost_usd is measured against.
    main_model_cost_usd: float
    # True when the gateway runs mock models: the answer is canned, and the
    # costs are estimates rather than charges.
    mocked: bool
