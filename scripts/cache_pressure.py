"""Fill the semantic cache past Redis's memory cap, and watch what Redis does.

Runs inside a gateway container, against the stack's own Redis:

    docker compose exec -T gateway python - < scripts/cache_pressure.py
    docker compose exec -T gateway python - --fill 3 < scripts/cache_pressure.py

It writes made-up entries -- random text and random vectors, the size of real
answers -- under an index of their own until they add up to --fill times the
cap. Then it reports whether Redis held the cap by evicting, whether any write
was refused, and whether the real cache's index still answers a search. The
made-up entries are deleted at the end; real cached answers evicted along the
way are not restored, so this is for a development stack, not a shared one.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import random
import string
import sys
import time

import numpy as np
from redis.asyncio import Redis
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from app.cache import RedisSemanticCache
from app.freshness import Freshness
from app.tiers.base import TierName

DIM = 384  # the gateway's embedding model, bge-small-en-v1.5
_WORDS = [
    "".join(random.choices(string.ascii_lowercase, k=random.randint(2, 9))) for _ in range(4000)
]


def text(chars: int) -> str:
    words, length = [], 0
    while length < chars:
        word = random.choice(_WORDS)
        words.append(word)
        length += len(word) + 1
    return " ".join(words)


def vector() -> np.ndarray:
    v = np.random.standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


async def snapshot(redis: Redis, index: str) -> dict:
    memory = await redis.info("memory")
    stats = await redis.info("stats")
    try:
        info = await redis.ft(index).info()
        docs, vector_mb = int(info["num_docs"]), float(info.get("vector_index_sz_mb", 0))
    except ResponseError:
        docs, vector_mb = 0, 0.0
    return {
        "used_mb": memory["used_memory"] / 2**20,
        "rss_mb": memory["used_memory_rss"] / 2**20,
        "evicted": stats["evicted_keys"],
        "docs": docs,
        "vector_mb": vector_mb,
    }


def line(label: str, s: dict, evicted_from: int) -> str:
    return (
        f"{label:<12} used {s['used_mb']:6.1f} MB  rss {s['rss_mb']:6.1f} MB  "
        f"entries {s['docs']:>7}  vector index {s['vector_mb']:5.1f} MB  "
        f"evicted {s['evicted'] - evicted_from:>7}"
    )


async def main() -> int:
    parser = argparse.ArgumentParser(prog="cache_pressure")
    parser.add_argument("--fill", type=float, default=2.0, help="write this many times the cap")
    parser.add_argument("--answer-chars", type=int, default=1500, help="size of each answer")
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()

    redis = Redis.from_url(
        os.getenv("REDIS_URL", "redis://localhost:6379/0"), decode_responses=True
    )
    memory = await redis.info("memory")
    cap = memory["maxmemory"]
    if not cap:
        print("Redis has no memory cap (maxmemory is 0): there is nothing to test.")
        return 2
    real_indexes = [i for i in await redis.execute_command("FT._LIST") if i.startswith("semcache")]

    cache = RedisSemanticCache(
        redis,
        mode="pressure",
        ttls={Freshness.LASTING: 3600},
        schema_version=f"pressure{int(time.time())}",
        model_id="pressure",
        dim=DIM,
    )
    await cache.ensure_index()
    before = await snapshot(redis, cache.index_name)
    print(
        f"cap {cap / 2**20:.0f} MB, policy {memory['maxmemory_policy']}; writing "
        f"{args.fill:g}x the cap in entries of ~{args.answer_chars} characters"
    )
    print(line("before", before, before["evicted"]))
    peak_rss = before["rss_mb"]

    payload = args.answer_chars + 100 + DIM * 4  # answer, prompt and vector, in bytes
    target = int(args.fill * cap / payload)
    written = refused = 0
    started = time.perf_counter()

    async def put(i: int) -> None:
        nonlocal written, refused
        try:
            await cache.put(
                f"pressure question {i}: {text(80)}",
                text(args.answer_chars),
                TierName.SONNET,
                tenant="pressure",
                vector=vector(),
                freshness=Freshness.LASTING,
            )
            written += 1
        except ResponseError:  # OOM: at the cap with nothing it may evict
            refused += 1

    for start in range(0, target, args.concurrency):
        await asyncio.gather(*(put(i) for i in range(start, min(start + args.concurrency, target))))
        if (start // args.concurrency) % max(1, 5000 // args.concurrency) == 0 and start:
            now = await snapshot(redis, cache.index_name)
            peak_rss = max(peak_rss, now["rss_mb"])
            print(line(f"{start:>8} put", now, before["evicted"]))

    after = await snapshot(redis, cache.index_name)
    peak_rss = max(peak_rss, after["rss_mb"])
    print(line("after", after, before["evicted"]))
    elapsed = time.perf_counter() - started

    searches_ok = True
    for index in real_indexes:
        try:
            query = Query("*=>[KNN 1 @embedding $vec AS distance]").return_fields("distance")
            await redis.ft(index).search(query.dialect(2), {"vec": vector().tobytes()})
        except ResponseError as exc:
            searches_ok = False
            print(f"search on {index} failed: {exc}")

    await redis.ft(cache.index_name).dropindex(delete_documents=True)
    cleaned = await snapshot(redis, cache.index_name)
    await redis.aclose()

    held = after["used_mb"] <= cap / 2**20 * 1.02
    evicted = after["evicted"] - before["evicted"]
    per_entry_kb = after["used_mb"] * 1024 / after["docs"] if after["docs"] else 0.0
    print()
    print(f"wrote {written} entries in {elapsed:.0f}s; {refused} writes refused")
    print(f"  held the cap:       {'yes' if held else 'NO'} ({after['used_mb']:.1f} MB used)")
    print(f"  evicted to do it:   {evicted} keys")
    print(f"  resident at peak:   {peak_rss:.1f} MB, sampled -- what the container limit must fit")
    print(
        f"  real index search:  {'ok' if searches_ok else 'FAILED'} ({len(real_indexes)} index(es))"
    )
    if per_entry_kb:
        print(
            f"  at the cap:         {after['docs']} entries, ~{per_entry_kb:.1f} KB each in Redis"
        )
    print(f"  after cleanup:      used {cleaned['used_mb']:.1f} MB")
    return 0 if held and evicted and not refused and searches_ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
