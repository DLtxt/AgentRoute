"""FastAPI gateway.

The request path itself -- exact repeat, then similar, then new -- lives in
app.router. This module wires it up: Redis, the embedding model, the tiers and
the guardrails are built once at startup and shared by every request.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, Response, status
from fastapi.responses import JSONResponse

from app.auth import authorize, build_auth_config
from app.cache import RedisSemanticCache, connect
from app.config import get_settings
from app.embedding import FastEmbedEmbedder
from app.freshness import Freshness
from app.guardrails import CapabilityDenied, Guardrails, load_manifests
from app.logging_config import configure_logging
from app.models import QueryRequest, QueryResponse
from app.router import Router, RouterConfig
from app.stats import Stats
from app.tiers.base import TierNotAvailable, TierUpstreamError
from app.tiers.registry import build_registry

log = logging.getLogger("gateway")


# Each pod publishes its own in-flight gauge under this prefix. The key
# carries a short TTL so a pod that dies stops counting within seconds instead
# of inflating the total forever -- the leak that ruled out the Redis
# list-length approach in the first place.
# One hash, one field per pod -- not one key per pod. Reading per-pod keys
# meant SCAN MATCH, which walks the whole keyspace and filters client-side. That
# is O(total keys), and this Redis also holds the response cache: under load the
# cache grew past fifty thousand entries, the metric scrape slowed until KEDA's
# poll timed out, and the autoscaler lost its signal precisely when load was
# highest. HGETALL over one hash is O(pods).
INFLIGHT_KEY = "inflight"
INFLIGHT_TTL_SECONDS = 6
INFLIGHT_SAMPLE_SECONDS = 0.5
# Publish a rolling mean rather than the instantaneous count. In-flight is a
# gauge that swings hard between samples -- one measured run saw it read 35,
# then 4, then 1.75 within thirty seconds under steady load -- and an autoscaler
# fed that signal adds and removes pods chasing noise. Averaging over ten
# seconds tracks sustained pressure and ignores momentary spikes.
INFLIGHT_WINDOW_SECONDS = 10.0


async def _publish_inflight(app: FastAPI) -> None:
    """Publish this pod's smoothed in-flight load to Redis once a second.

    Autoscaling needs the total across every gateway pod. An in-process counter
    can only report one pod's share, and any HTTP endpoint serving it is
    reached through a Service that picks a backend at random -- so a scraper
    would sample one pod and call it the cluster. Redis is the one place every
    pod can write and any component can read the whole picture.
    """
    identity = os.getenv("HOSTNAME") or socket.gethostname()
    window = max(1, int(INFLIGHT_WINDOW_SECONDS / INFLIGHT_SAMPLE_SECONDS))
    samples: deque[int] = deque(maxlen=window)
    ticks = 0
    while True:
        try:
            samples.append(app.state.stats.in_flight)
            ticks += 1
            # Sample twice as often as we publish, so the value written is not
            # decided by whichever instant the publish happened to land on.
            if ticks % 2 == 0:
                mean = sum(samples) / len(samples)
                # Hash fields carry no TTL, so the write timestamp travels with
                # the value and readers drop stale pods themselves. A pod that
                # dies stops counting within INFLIGHT_TTL_SECONDS rather than
                # inflating the total forever.
                await app.state.redis.hset(INFLIGHT_KEY, identity, f"{mean:.3f}:{time.time():.0f}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a metrics blip must not kill serving
            log.warning("inflight.publish_failed", extra={"error": str(exc)})
        await asyncio.sleep(INFLIGHT_SAMPLE_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)

    redis = connect(settings.redis_url)
    # Loaded once per process: about 0.6 s and 150 MB, then ~10 ms a prompt.
    embedder = FastEmbedEmbedder(
        settings.embedding_model,
        cache_dir=settings.embedding_cache_dir,
        threads=settings.embedding_threads,
        local_files_only=settings.embedding_local_only,
    )
    cache = RedisSemanticCache(
        redis,
        mode=settings.mode,
        ttls={
            Freshness.LASTING: settings.cache_ttl_lasting_seconds,
            Freshness.DATED: settings.cache_ttl_dated_seconds,
        },
        schema_version=settings.cache_schema_version,
        model_id=embedder.model_id,
        dim=embedder.dim,
    )
    app.state.settings = settings
    app.state.redis = redis
    app.state.cache = cache
    app.state.stats = Stats(started_at=time.time())
    app.state.tiers = build_registry(settings)
    app.state.guardrails = Guardrails(load_manifests())
    app.state.auth = build_auth_config(settings.gateway_api_keys, settings.rate_limit_per_minute)
    app.state.router = Router(
        cache=cache,
        embedder=embedder,
        tiers=app.state.tiers,
        guardrails=app.state.guardrails,
        stats=app.state.stats,
        config=RouterConfig(
            cheap=settings.cheap_tier,
            main=settings.main_tier,
            medium_cutoff=settings.medium_cutoff,
        ),
    )
    try:
        await cache.ensure_index()
    except Exception as exc:  # noqa: BLE001 - Redis may not be up yet; /readyz retries
        log.warning("cache.index_not_ready", extra={"error": str(exc)})

    publisher = asyncio.create_task(_publish_inflight(app))

    log.info(
        "gateway.startup",
        extra={
            "mode": settings.mode,
            "cheap_tier": settings.cheap_tier.value,
            "main_tier": settings.main_tier.value,
            "medium_cutoff": settings.medium_cutoff,
            "embedding_model": embedder.model_id,
            "auth_enabled": bool(settings.gateway_api_keys),
            "cache_ttl_seconds": {
                "lasting": settings.cache_ttl_lasting_seconds,
                "dated": settings.cache_ttl_dated_seconds,
            },
            "redis_url": settings.redis_url,
        },
    )
    try:
        yield
    finally:
        publisher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await publisher
        await app.state.tiers.aclose()
        await redis.aclose()
        log.info("gateway.shutdown")


app = FastAPI(title="AI Router", version="0.1.0", lifespan=lifespan)


@app.exception_handler(TierNotAvailable)
async def tier_not_available(request: Request, exc: TierNotAvailable) -> JSONResponse:
    """A configured-but-unimplemented tier is a config problem, not a crash."""
    log.warning("tier.unavailable", extra={"error": str(exc)})
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


@app.exception_handler(CapabilityDenied)
async def capability_denied(request: Request, exc: CapabilityDenied) -> JSONResponse:
    """A guardrail refusal is an authorization result, not an error."""
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={
            "detail": str(exc),
            "tier": exc.tier.value,
            "capability": exc.capability,
        },
    )


@app.exception_handler(TierUpstreamError)
async def tier_upstream_failed(request: Request, exc: TierUpstreamError) -> JSONResponse:
    """An upstream model provider failed. That is a bad gateway, not a bug."""
    log.error("tier.upstream_failed", extra={"error": str(exc)})
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": str(exc)},
    )


@app.get("/healthz")
async def healthz() -> dict:
    """Liveness: is the process alive? Deliberately checks nothing else."""
    return {"status": "ok"}


@app.get("/readyz")
async def readyz(request: Request, response: Response) -> dict:
    """Readiness: can this replica actually serve traffic?

    The custom load balancer's health check and Kubernetes' readiness probe
    both consume this endpoint. That is the same concept, not a coincidence.
    It also says whether this replica calls real models ("live") or mock ones,
    so a load driver can refuse to spend money nobody approved.
    """
    mode = request.app.state.settings.mode
    try:
        await request.app.state.redis.ping()
        # Creates the vector index if it is missing: on first start, if Redis
        # was not up yet, or after Redis restarted and lost it.
        await request.app.state.cache.ensure_index()
    except Exception as exc:  # noqa: BLE001 - report any backend failure as not-ready
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        log.warning("readyz.failed", extra={"error": str(exc)})
        return {"status": "not ready", "redis": "unreachable", "mode": mode}
    return {"status": "ready", "redis": "ok", "mode": mode}


@app.get("/stats")
async def stats(request: Request) -> dict:
    """This replica's counters, plus what the shared cache holds in Redis."""
    config = request.app.state.router.config
    try:
        redis = await request.app.state.cache.usage()
    except Exception as exc:  # noqa: BLE001 - the counters are still worth returning
        redis = {"error": str(exc)}
    return {
        **request.app.state.stats.snapshot(),
        "redis": redis,
        "routing": {
            "cheap_tier": config.cheap.value,
            "main_tier": config.main.value,
            "medium_cutoff": config.medium_cutoff,
        },
        "guardrails": request.app.state.guardrails.snapshot(),
    }


@app.get("/scale-metric")
async def scale_metric(request: Request) -> dict:
    """In-flight concurrency, for KEDA's metrics-api scaler in Phase 4.

    The obvious choice — KEDA's Redis list-length scaler — does not work here:
    the gateway is synchronous, so nothing is ever enqueued and LLEN would sit
    at zero forever.
    """
    return {"in_flight": request.app.state.stats.in_flight}


@app.post("/query", response_model=QueryResponse)
async def query(
    payload: QueryRequest,
    request: Request,
    identity: str = Depends(authorize),
) -> QueryResponse:
    st: Stats = request.app.state.stats
    st.inflight_inc()
    try:
        # The caller's identity partitions the cache: one API key's prompts
        # and answers are never served or shown to another.
        return await request.app.state.router.answer(
            payload.prompt,
            payload.capabilities,
            tenant=identity,
            request_id=str(uuid.uuid4()),
        )
    finally:
        st.inflight_dec()
