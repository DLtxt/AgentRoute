"""Cached answers in Redis 8, found by exact text or by meaning.

One Redis hash per answer:

    semcache:{schema}:{embedding model}:{mode}:{tenant}:{digest}
        prompt, answer, tier, created_at   the answer, and which model wrote it
        freshness                          its label: lasting or dated (app.freshness)
        tenant, mode                       TAG fields: a search stays inside one caller
        embedding                          FLOAT32 vector (HNSW, cosine), absent when the
                                           prompt was too long to embed

The key ends in a digest of the normalized prompt, so an exact repeat costs one
HMGET on a key computed from the prompt -- no embedding, no search. The same
hashes are indexed for vector search, so the most similar cached prompt is one
KNN query restricted to the caller's tenant and mode.

What the key segments keep apart:
  mode     mock answers never reach live callers. Load tests run in mock mode,
           and without this they would fill the live cache with canned text.
  tenant   one API key's prompts and answers never reach another key -- as a
           cached answer, or as the reference the cheap model is shown.
  model    vectors from different embedding models are not comparable, so
           changing the model starts a fresh index rather than a wrong one.

Every entry expires: its label sets how long it lives -- 30 days for a lasting
answer, 1 day for a dated one -- and live and personal answers are never
stored. An answer stored again under a reworded prompt keeps its original
created_at and expires when the original would: reuse must not make an answer
live longer. Redis runs with maxmemory-policy volatile-lru, so at its memory
cap it evicts the least recently used entries first.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialBackoff
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.freshness import CACHEABLE, Freshness
from app.tiers.base import TierName

_WHITESPACE = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?.!]+$")
_SLUG = re.compile(r"[^a-z0-9]+")


def normalize(prompt: str) -> str:
    """What two prompts must share to count as an exact repeat.

    Case, runs of whitespace and end punctuation are dropped; nothing else is.
    """
    return _TRAILING.sub("", _WHITESPACE.sub(" ", prompt.strip().casefold()))


def prompt_digest(prompt: str) -> str:
    return hashlib.sha256(normalize(prompt).encode()).hexdigest()


@dataclass(frozen=True)
class CachedAnswer:
    prompt: str
    answer: str
    tier: TierName  # the model that wrote the answer
    created_at: float
    freshness: Freshness


@dataclass(frozen=True)
class Neighbour:
    entry: CachedAnswer
    similarity: float


class SemanticCache(Protocol):
    async def ensure_index(self) -> None: ...

    async def exact(self, prompt: str, *, tenant: str) -> CachedAnswer | None: ...

    async def nearest(self, vector: np.ndarray, *, tenant: str) -> Neighbour | None: ...

    async def put(
        self,
        prompt: str,
        answer: str,
        tier: TierName,
        *,
        tenant: str,
        vector: np.ndarray | None,
        freshness: Freshness,
        created_at: float | None = None,
    ) -> int | None: ...

    async def usage(self) -> dict: ...


def connect(url: str) -> Redis:
    """The gateway's Redis client, shared by the cache, the rate limiter and
    the load reporter: text replies, and a retry when Redis drops a connection.

    A Redis restart closes every pooled connection, and without a retry the
    next command on each one fails: a burst of failed requests on every
    replica, right after Redis is back. The retry reconnects and sends the
    command again. Every command the gateway sends is safe to send twice
    except the rate limiter's INCR, which would count one request twice if a
    connection broke after Redis applied it but before the reply arrived.
    """
    return Redis.from_url(
        url,
        decode_responses=True,
        # Waits 0.1, 0.2 and 0.4 s: enough for a blip, and a real outage
        # still fails in under a second.
        retry=Retry(ExponentialBackoff(cap=0.5, base=0.05), retries=3),
        retry_on_error=[RedisConnectionError, RedisTimeoutError],
    )


def _missing_index(exc: ResponseError) -> bool:
    text = str(exc).lower()
    return "not found" in text or "no such index" in text or "unknown index" in text


def _entry(
    prompt: str, answer: str, tier: str, created_at: str, freshness: str | None
) -> CachedAnswer | None:
    try:
        return CachedAnswer(prompt, answer, TierName(tier), float(created_at), Freshness(freshness))
    except (TypeError, ValueError):
        # Written by another version: a tier this one does not know, or no
        # label (entries from before labels). A miss, not a 500 on every repeat
        # of the prompt until the entry expires; the answer written in its
        # place replaces it.
        return None


class RedisSemanticCache:
    def __init__(
        self,
        redis: Redis,
        *,
        mode: str,
        ttls: Mapping[Freshness, int],
        schema_version: str,
        model_id: str,
        dim: int,
    ) -> None:
        if not set(ttls) <= CACHEABLE:
            unstorable = ", ".join(sorted(f.value for f in set(ttls) - CACHEABLE))
            raise ValueError(f"{unstorable} answers are never cached, so they take no TTL")
        model = _SLUG.sub("-", model_id.lower()).strip("-")
        self._redis = redis
        self._mode = mode
        # Only the labels listed here are stored; the others never are.
        self._ttls = dict(ttls)
        self._dim = dim
        self.prefix = f"semcache:{schema_version}:{model}:"
        self.index_name = f"semcache-idx:{schema_version}:{model}"
        self._index_seen = False

    def key(self, prompt: str, tenant: str) -> str:
        return f"{self.prefix}{self._mode}:{tenant}:{prompt_digest(prompt)}"

    async def ensure_index(self, *, recheck: bool = False) -> None:
        """Create the vector index unless it exists. Safe to race between replicas.

        Checks Redis once; after that it returns at once unless `recheck` --
        readiness probes call it every few seconds. A lost index is noticed by
        nearest() instead, which rebuilds it.
        """
        if self._index_seen and not recheck:
            return
        index = self._redis.ft(self.index_name)
        try:
            await index.info()
            self._index_seen = True
            return
        except ResponseError as exc:
            if not _missing_index(exc):
                raise
        try:
            await index.create_index(
                [
                    TagField("tenant"),
                    TagField("mode"),
                    VectorField(
                        "embedding",
                        "HNSW",
                        {"TYPE": "FLOAT32", "DIM": self._dim, "DISTANCE_METRIC": "COSINE"},
                    ),
                ],
                definition=IndexDefinition(prefix=[self.prefix], index_type=IndexType.HASH),
            )
        except ResponseError as exc:
            # Another replica created it between our check and our create.
            if "already exists" not in str(exc).lower():
                raise
        self._index_seen = True

    async def exact(self, prompt: str, *, tenant: str) -> CachedAnswer | None:
        # HMGET of the text fields only: the client decodes replies as UTF-8,
        # and the binary embedding field would not survive that.
        prompt_, answer, tier, created_at, freshness = await self._redis.hmget(
            self.key(prompt, tenant), ["prompt", "answer", "tier", "created_at", "freshness"]
        )
        if answer is None:
            return None
        return _entry(prompt_, answer, tier, created_at, freshness)

    async def nearest(self, vector: np.ndarray, *, tenant: str) -> Neighbour | None:
        query = (
            Query("(@tenant:{$tenant} @mode:{$mode})=>[KNN 1 @embedding $vec AS distance]")
            .return_fields("prompt", "answer", "tier", "created_at", "freshness", "distance")
            .sort_by("distance")
            .paging(0, 1)
            .dialect(2)
        )
        params = {
            "tenant": tenant,
            "mode": self._mode,
            "vec": np.asarray(vector, dtype=np.float32).tobytes(),
        }
        try:
            result = await self._redis.ft(self.index_name).search(query, query_params=params)
        except ResponseError as exc:
            if not _missing_index(exc):
                raise
            # Redis keeps nothing on disk, so a restart takes the index with
            # it. Rebuild it; this lookup is a miss either way. The index picks
            # up entries already stored under its prefix as it is created.
            await self.ensure_index(recheck=True)
            return None
        if not result.docs:
            return None
        doc = result.docs[0]
        entry = _entry(
            doc.prompt, doc.answer, doc.tier, doc.created_at, getattr(doc, "freshness", None)
        )
        if entry is None:
            return None
        # Cosine distance runs from 0 (same direction) to 2 (opposite).
        return Neighbour(entry, similarity=1.0 - float(doc.distance))

    async def put(
        self,
        prompt: str,
        answer: str,
        tier: TierName,
        *,
        tenant: str,
        vector: np.ndarray | None,
        freshness: Freshness,
        created_at: float | None = None,
    ) -> int | None:
        """Store an answer for as long as its label allows.

        Returns the seconds the entry will live, or None when it is not stored:
        a label that is never cached (live, personal), or an answer already
        past its lifetime. `created_at` is for an answer written earlier --
        the entry then expires when that answer's own entry does.
        """
        lifetime = self._ttls.get(freshness)
        if lifetime is None:
            return None
        now = time.time()
        created_at = now if created_at is None else created_at
        ttl = lifetime - int(now - created_at)
        if ttl <= 0:
            return None
        mapping: dict[str, str | bytes] = {
            "prompt": prompt,
            "answer": answer,
            "tier": tier.value,
            "created_at": f"{created_at:.3f}",
            "freshness": freshness.value,
            "tenant": tenant,
            "mode": self._mode,
        }
        if vector is not None:
            mapping["embedding"] = np.asarray(vector, dtype=np.float32).tobytes()
        key = self.key(prompt, tenant)
        async with self._redis.pipeline(transaction=True) as pipe:
            # Replace, not merge: an older entry for this prompt may carry an
            # embedding the new one should not inherit.
            pipe.delete(key)
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, ttl)
            await pipe.execute()
        return ttl

    async def usage(self) -> dict:
        """How full the cache is, against the Redis memory cap."""
        memory = await self._redis.info("memory")
        stats = await self._redis.info("stats")
        try:
            entries = int((await self._redis.ft(self.index_name).info())["num_docs"])
        except ResponseError:
            entries = 0
        return {
            # Every caller and both modes: what is held, not what one caller sees.
            "entries": entries,
            "used_mb": round(memory["used_memory"] / 2**20, 1),
            # 0 means no cap.
            "max_mb": round(memory["maxmemory"] / 2**20, 1),
            "eviction_policy": memory["maxmemory_policy"],
            # Every key Redis has evicted since it started, cache or not.
            "evicted_keys": stats["evicted_keys"],
        }
