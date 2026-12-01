"""The semantic cache: keys, normalization, and the Redis implementation.

The key tests need nothing. The Redis tests need Redis 8 (for its Query
Engine) and run only when REDIS_TEST_URL names one -- CI provides a service
container; locally, `make test-redis`, or:

    docker run -d --rm --name redis-test -p 56379:6379 redis:8.10.3-alpine
    REDIS_TEST_URL=redis://localhost:56379/0 pytest tests/test_cache.py

Each test works under its own key prefix and index, removed afterwards, so the
tests are safe against a Redis that holds other data.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
import uuid

import numpy as np
import pytest
from redis.exceptions import ResponseError

from app.cache import RedisSemanticCache, connect, normalize, prompt_digest
from app.freshness import Freshness
from app.tiers.base import TierName

MODEL = "BAAI/bge-small-en-v1.5"
TTLS = {Freshness.LASTING: 600, Freshness.DATED: 60}
LASTING = Freshness.LASTING


def cache_for(redis=None, *, mode="mock", schema="v1", model=MODEL, dim=4, ttls=None):
    return RedisSemanticCache(
        redis,
        mode=mode,
        ttls=TTLS if ttls is None else ttls,
        schema_version=schema,
        model_id=model,
        dim=dim,
    )


# --- normalization and keys -----------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "normal"),
    [
        ("  Hello   WORLD \n", "hello world"),
        ("What is the capital of France?", "what is the capital of france"),
        ("What is the capital of France?!  ", "what is the capital of france"),
        ("Explain C++.", "explain c++"),
        # Only the end: punctuation inside a prompt can change what it asks.
        ("What's 2.5 + 2.5?", "what's 2.5 + 2.5"),
    ],
)
def test_normalize(raw, normal):
    assert normalize(raw) == normal


def test_an_exact_repeat_ignores_case_spacing_and_end_punctuation():
    assert prompt_digest("Who wrote Emma?") == prompt_digest("  who wrote   EMMA ")


def test_a_one_word_difference_is_not_an_exact_repeat():
    assert prompt_digest("Turn on dark mode") != prompt_digest("Turn off dark mode")


def test_key_layout():
    key = cache_for().key("Who wrote Emma?", "3fa9c0d2e1b4")
    digest = prompt_digest("who wrote emma")
    assert key == f"semcache:v1:baai-bge-small-en-v1-5:mock:3fa9c0d2e1b4:{digest}"


def test_mode_and_caller_each_get_their_own_keys():
    """A mock-mode load test must not be readable by a live request, and no
    caller may read another's answers."""
    assert cache_for(mode="mock").key("hi", "a") != cache_for(mode="live").key("hi", "a")
    assert cache_for().key("hi", "a") != cache_for().key("hi", "b")


def test_a_new_embedding_model_starts_a_new_index():
    old, new = cache_for(), cache_for(model="BAAI/bge-base-en-v1.5")
    assert old.prefix != new.prefix and old.index_name != new.index_name
    assert old.prefix.startswith("semcache:v1:") and old.index_name.startswith("semcache-idx:v1:")


def test_the_cache_cannot_be_given_a_ttl_for_live_answers():
    with pytest.raises(ValueError, match="live answers are never cached"):
        cache_for(ttls={**TTLS, Freshness.LIVE: 60})


@pytest.mark.parametrize("label", [Freshness.LIVE, Freshness.PERSONAL])
async def test_live_and_personal_answers_are_never_stored(label):
    # Refused before Redis is touched: there is no client here at all.
    assert (
        await cache_for(None).put(
            "q", "a", TierName.SONNET, tenant="a", vector=None, freshness=label
        )
        is None
    )


# --- against a real Redis ---------------------------------------------------------

REDIS_URL = os.getenv("REDIS_TEST_URL")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="set REDIS_TEST_URL to run against Redis 8")


def unit(*xs: float) -> np.ndarray:
    v = np.array(xs, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
async def redis():
    from redis.asyncio import Redis

    client = Redis.from_url(REDIS_URL, decode_responses=True)
    yield client
    await client.aclose()


@pytest.fixture
async def schema(redis):
    """A schema version no other test or deployment uses; cleaned up after."""
    name = f"test{uuid.uuid4().hex[:10]}"
    yield name
    probe = cache_for(redis, schema=name)
    with contextlib.suppress(ResponseError):  # the test may not have created it
        await redis.ft(probe.index_name).dropindex(delete_documents=True)
    async for key in redis.scan_iter(match=f"{probe.prefix}*"):
        await redis.delete(key)


@needs_redis
async def test_a_connection_redis_drops_is_retried_not_failed(redis):
    """What a Redis restart does to every pooled connection: Redis closes it,
    and the next command sent on it would fail. The gateway's client
    reconnects and sends the command again."""
    client = connect(REDIS_URL)
    key = f"test:probe:{uuid.uuid4().hex}"
    try:
        await client.set(key, "1", ex=60)
        await redis.client_kill_filter(_id=await client.client_id())
        assert await client.get(key) == "1"
    finally:
        await client.delete(key)
        await client.aclose()


@needs_redis
async def test_creating_the_index_twice_is_harmless(redis, schema):
    cache = cache_for(redis, schema=schema)
    await cache.ensure_index()
    await cache.ensure_index(recheck=True)
    # A second replica racing the first.
    await cache_for(redis, schema=schema).ensure_index()


@needs_redis
async def test_exact_lookup_round_trip(redis, schema):
    cache = cache_for(redis, schema=schema)
    await cache.put(
        "Who wrote Emma?",
        "Jane Austen.",
        TierName.SONNET,
        tenant="a",
        vector=None,
        freshness=Freshness.DATED,
    )
    hit = await cache.exact("who wrote emma", tenant="a")
    assert (hit.prompt, hit.answer, hit.tier, hit.freshness) == (
        "Who wrote Emma?",
        "Jane Austen.",
        TierName.SONNET,
        Freshness.DATED,
    )
    assert abs(hit.created_at - time.time()) < 5
    assert await cache.exact("who wrote emma", tenant="b") is None
    assert await cache.exact("who wrote persuasion", tenant="a") is None


@needs_redis
@pytest.mark.parametrize(("label", "ttl"), [(Freshness.LASTING, 600), (Freshness.DATED, 60)])
async def test_the_label_sets_the_expiry(redis, schema, label, ttl):
    cache = cache_for(redis, schema=schema)
    stored = await cache.put(
        "q", "a", TierName.HAIKU, tenant="a", vector=unit(1, 0, 0, 0), freshness=label
    )
    assert stored == ttl
    assert ttl - 5 <= await redis.ttl(cache.key("q", "a")) <= ttl


@needs_redis
async def test_a_reused_answer_expires_with_the_original(redis, schema):
    cache = cache_for(redis, schema=schema)
    put = cache.put
    await put(
        "q2",
        "a",
        TierName.HAIKU,
        tenant="a",
        vector=None,
        freshness=Freshness.DATED,
        created_at=time.time() - 50,
    )
    assert 5 <= await redis.ttl(cache.key("q2", "a")) <= 10
    # Already past its original's lifetime: not stored at all.
    assert (
        await put(
            "q3",
            "a",
            TierName.HAIKU,
            tenant="a",
            vector=None,
            freshness=Freshness.DATED,
            created_at=time.time() - 61,
        )
        is None
    )
    assert await cache.exact("q3", tenant="a") is None


@needs_redis
async def test_nearest_finds_the_most_similar_prompt_of_the_same_caller(redis, schema):
    cache = cache_for(redis, schema=schema)
    await cache.ensure_index()
    for prompt, answer, tenant, vector in (
        ("north", "N", "a", unit(1, 0, 0, 0)),
        ("east", "E", "a", unit(0, 1, 0, 0)),
        ("other", "X", "b", unit(1, 0.1, 0, 0)),
    ):
        await cache.put(
            prompt, answer, TierName.SONNET, tenant=tenant, vector=vector, freshness=LASTING
        )

    query = unit(0.9, 0.1, 0, 0)
    found = await cache.nearest(query, tenant="a")
    assert found.entry.answer == "N" and found.entry.freshness is LASTING
    assert found.similarity == pytest.approx(float(np.dot(query, unit(1, 0, 0, 0))), abs=1e-4)
    assert (await cache.nearest(query, tenant="b")).entry.answer == "X"
    assert await cache.nearest(query, tenant="nobody") is None


@needs_redis
async def test_nearest_stays_inside_one_mode(redis, schema):
    mock, live = cache_for(redis, schema=schema), cache_for(redis, schema=schema, mode="live")
    await mock.ensure_index()
    await mock.put(
        "q", "canned", TierName.SONNET, tenant="a", vector=unit(1, 0, 0, 0), freshness=LASTING
    )
    assert await live.nearest(unit(1, 0, 0, 0), tenant="a") is None
    assert await live.exact("q", tenant="a") is None


@needs_redis
async def test_an_entry_without_a_vector_is_found_only_word_for_word(redis, schema):
    cache = cache_for(redis, schema=schema)
    await cache.ensure_index()
    await cache.put("long", "answer", TierName.SONNET, tenant="a", vector=None, freshness=LASTING)
    assert await cache.exact("long", tenant="a") is not None
    assert await cache.nearest(unit(1, 0, 0, 0), tenant="a") is None


@needs_redis
async def test_storing_again_replaces_the_old_vector(redis, schema):
    cache = cache_for(redis, schema=schema)
    await cache.ensure_index()
    await cache.put(
        "q", "first", TierName.SONNET, tenant="a", vector=unit(1, 0, 0, 0), freshness=LASTING
    )
    await cache.put("q", "second", TierName.SONNET, tenant="a", vector=None, freshness=LASTING)
    assert (await cache.exact("q", tenant="a")).answer == "second"
    assert await cache.nearest(unit(1, 0, 0, 0), tenant="a") is None


@needs_redis
async def test_an_entry_from_before_labels_is_a_miss(redis, schema):
    """Phase 2 wrote entries with no label. They read as misses -- not errors --
    and the answer written in their place replaces them."""
    cache = cache_for(redis, schema=schema)
    await cache.ensure_index()
    key = cache.key("old", "a")
    await redis.hset(
        key,
        mapping={
            "prompt": "old",
            "answer": "unlabelled",
            "tier": "sonnet",
            "created_at": f"{time.time():.3f}",
            "tenant": "a",
            "mode": "mock",
        },
    )
    await redis.hset(key, "embedding", unit(1, 0, 0, 0).tobytes())
    assert await cache.exact("old", tenant="a") is None
    assert await cache.nearest(unit(1, 0, 0, 0), tenant="a") is None


@needs_redis
async def test_a_lost_index_is_rebuilt_from_the_entries_still_stored(redis, schema):
    cache = cache_for(redis, schema=schema)
    await cache.ensure_index()
    await cache.put(
        "q", "kept", TierName.SONNET, tenant="a", vector=unit(1, 0, 0, 0), freshness=LASTING
    )
    # What a Redis restart would do to the index, minus the entries.
    await redis.ft(cache.index_name).dropindex(delete_documents=False)

    assert await cache.nearest(unit(1, 0, 0, 0), tenant="a") is None  # the lookup that notices
    found = None
    for _ in range(50):  # the new index picks up existing entries in the background
        found = await cache.nearest(unit(1, 0, 0, 0), tenant="a")
        if found:
            break
        await asyncio.sleep(0.02)
    assert found is not None and found.entry.answer == "kept"


@needs_redis
async def test_unicode_and_newlines_survive(redis, schema):
    cache = cache_for(redis, schema=schema)
    prompt = "Translate:\n« naïve café » — 東京"
    await cache.put(
        prompt, "ok ✓", TierName.SONNET, tenant="a", vector=unit(0, 0, 1, 0), freshness=LASTING
    )
    assert (await cache.exact(prompt, tenant="a")).answer == "ok ✓"


@needs_redis
async def test_usage_reports_entries_and_the_memory_cap(redis, schema):
    cache = cache_for(redis, schema=schema)
    await cache.ensure_index()
    await cache.put(
        "q", "a", TierName.SONNET, tenant="a", vector=unit(1, 0, 0, 0), freshness=LASTING
    )
    usage = await cache.usage()
    assert usage["entries"] == 1
    assert usage["used_mb"] > 0
    assert set(usage) == {"entries", "used_mb", "max_mb", "eviction_policy", "evicted_keys"}
