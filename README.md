# AI-Router

A cost-aware gateway for LLM requests. Each request gets the cheapest answer that is still right: one already in the cache, one from a cheap model (Claude Haiku 5.5), or one from the main model (Claude Sonnet 5.5). A semantic cache in Redis decides which, by how close the prompt is to what the same caller asked before. Around it are a hand-built load balancer, capability guardrails, authentication and rate limiting.

You can run it locally or on a cloud cluster, on Docker Compose or on Kubernetes with autoscaling. [`plan.md`](plan.md) is the implementation reference written for the earlier, classifier-based design; this README describes the system as it is now.

---

## Quick start

```bash
docker compose up -d
curl -s localhost:8000/readyz
```

That starts the load balancer, three gateway replicas and Redis. Mock mode is the default, so no credentials are needed and nothing is spent.

Send a query:

```bash
curl -s -X POST localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"prompt":"What is the capital of France?"}' | jq '{band, tier, cached, freshness, reason}'
```

It is new, so the main model answers it (`"band": "low"`). Ask it again, even in different case or punctuation, and the cached answer comes back in a few milliseconds with no model call (`"band": "high"`). Reword it — `What's the capital city of France?` — and it goes to the cheap model, which is shown the cached answer and reuses it (`"band": "medium"`, `"reused": true`).

`make demo` walks through every band on a fresh cache.

Stop everything:

```bash
docker compose down -v
```

---

## How a request is routed

1. **An exact repeat** of something the same caller asked before, ignoring case, spacing and end punctuation, gets the cached answer. No model is called. This is the *high* band.
2. Otherwise the gateway embeds the prompt locally (`BAAI/bge-small-en-v1.5`, about 10 ms) and finds the caller's most similar cached prompt with Redis vector search. **At 0.81 similarity or more**, the prompt goes to the cheap model, shown the cached question and answer. The cheap model replies with one word to return the cached answer, or writes its own. This is the *medium* band.
3. **Everything else goes to the main model**: the *low* band. So do prompts longer than the embedding model's 512-token window, and medium-band prompts the cheap model declines or is not allowed to take.

Two guards keep the cached answer away from the cheap model when similarity is misleading: when the numbers differ (`Convert 5 miles…` against `Convert 50 miles…`), and when the same words are reordered (`Convert 100 USD to EUR` against `Convert 100 EUR to USD`). The cheap model then writes its own answer.

### Why similar prompts are not served straight from the cache

That is what most semantic caches do, and the calibration pairs show why it is unsafe. `python -m app.calibrate` scores 70 hand-written pairs with the gateway's embedding model. Rewordings of the same question score 0.835–0.985, and questions that need a different answer score just as high:

| Near-miss | Example | Similarity |
|---|---|---|
| The same words, the other way round | Can a landlord sue a tenant… / Can a tenant sue a landlord… | 0.999 |
| The same pasted text, a different question | Here is our refund policy… | 0.988 |
| One word flipped | How do I turn on / off dark mode in Chrome? | 0.970 |
| A different thing | How do I reverse a list in Python / JavaScript? | 0.954 |

Serving on similarity alone, even with the guards, a cutoff of 0.90 would serve 19 of the 30 rewordings, and the wrong answer to 9 of the 40 near-misses. At 0.99 it serves no near-misses and 1 rewording. No cutoff separates the two, so a model makes the call. At 0.81, all 30 rewordings reach the cheap model. Of the 40 near-misses, 18 reach it with the cached answer on offer, which it must turn down, and the guards hold the answer back from 10 more.

### Freshness

Whichever model writes an answer also labels how long it stays correct. The label decides whether, and for how long, the answer is cached:

| Label | Example | Cached for |
|---|---|---|
| `lasting` | Who wrote Pride and Prejudice? | 30 days |
| `dated` | What is the latest version of Python? | 1 day |
| `live` | What's the weather in Paris right now? | never |
| `personal` | Where is my order? | never |

An answer with no label, or cut off at `MAX_TOKENS`, is not cached either. The label line is removed before the caller sees the answer.

### Callers never share answers

The cache is partitioned by API key: one key's prompts and answers are never served to another. With authentication off, every caller shares one partition.

### Mock mode

With `MOCK_TIERS=true` the models are stand-ins. They return canned answers after a realistic delay (300 ms for Haiku, 800 ms for Sonnet) and guess freshness labels from keywords, and the cheap model accepts every cached answer it is offered. Costs are estimated at real prices from the length of the text. Routing, caching, the balancer and the guardrails all run for real.

---

## Prerequisites

| Requirement | Needed for |
|---|---|
| Docker + Compose | Everything |
| Python 3.11+ | Tests, calibration, measurement, load testing |
| Anthropic API key | Live mode only |

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
```

The image includes the embedding model. Host-run tools download it (about 65 MB) into `models/fastembed` on first use; running `python -m app.calibrate` once fetches it.

---

## Configuration

Copy `.env.example` to `.env` and edit. Docker Compose reads it automatically, and host-run tools load it too.

| Variable | Default | Purpose |
|---|---|---|
| `MOCK_TIERS` | `true` | Stand-in models: no credentials, no spend |
| `ANTHROPIC_API_KEY` | — | Required when `MOCK_TIERS=false` |
| `CHEAP_TIER` | `haiku` | Model for the medium band |
| `MAIN_TIER` | `sonnet` | Model for the low band |
| `MEDIUM_CUTOFF` | `0.81` | Similarity at which a prompt goes to the cheap model |
| `MAX_TOKENS` | `2048` | Cap per model call, thinking included |
| `HAIKU_EFFORT`, `SONNET_EFFORT` | `low` | `low`, `medium`, `high`, `xhigh` or `max` |
| `HAIKU_THINKING`, `SONNET_THINKING` | `adaptive` | `adaptive` or `off` |
| `CACHE_TTL_LASTING_SECONDS` | `2592000` | How long a `lasting` answer is cached (30 days) |
| `CACHE_TTL_DATED_SECONDS` | `86400` | How long a `dated` answer is cached (1 day) |
| `CACHE_SCHEMA_VERSION` | `v1` | Change it to start from an empty cache |
| `EMBEDDING_THREADS` | `1` | Threads per embedding; one keeps replicas from competing for cores |
| `GATEWAY_API_KEYS` | empty | Comma-separated caller keys; empty disables auth |
| `RATE_LIMIT_PER_MINUTE` | `120` | Per key, shared across replicas; `0` disables |
| `LB_STRATEGY` | `least_connections` | Or `round_robin` |
| `LB_FAILURE_THRESHOLD` | `3` | Consecutive failures before a circuit opens |
| `LB_COOLDOWN_SECONDS` | `30` | Time before a half-open probe |
| `LB_UPSTREAM_TIMEOUT_SECONDS` | `120` | How long to wait on a replica |
| `REDIS_URL` | `redis://redis:6379/0` | Cache, rate limits and the autoscaling gauge |
| `LOG_LEVEL` | `INFO` | |

---

## Running

### Mock mode (default)

```bash
docker compose up -d
```

No credentials, no network calls, no spend. Always use this for load testing.

If your `.env` sets `MOCK_TIERS=false`, plain `docker compose up` runs real models. A variable set on the command line wins over `.env`:

```bash
MOCK_TIERS=true docker compose up -d
curl -s localhost:8000/readyz        # "modes": ["mock"]
```

### Live mode

```bash
# .env: ANTHROPIC_API_KEY=sk-ant-...
MOCK_TIERS=false docker compose up -d
curl -s localhost:8000/readyz        # "modes": ["live"]
```

Without a key the gateway still starts, and each request returns 503 with a message naming the missing key.

### With authentication

```bash
GATEWAY_API_KEYS=your-key docker compose up -d
curl -X POST localhost:8000/query -H 'x-api-key: your-key' ...
```

---

## Endpoints

The balancer listens on port 8000. Gateway replicas publish no host port.

| Endpoint | Purpose |
|---|---|
| `POST /query` | Route and answer a prompt |
| `GET /healthz` | Liveness |
| `GET /readyz` | Readiness. The balancer reports its usable replicas and whether they run mock or live models; a gateway pings Redis and reports its own mode |
| `GET /stats` | Balancer: per-replica distribution and circuit state. Gateway: bands, cache hits, freshness labels, Redis memory, and cost against the main model alone |
| `GET /scale-metric` | Gateway in-flight concurrency, for KEDA |

`localhost:8000/stats` is the balancer's. Each gateway keeps its own counters:

```bash
docker compose exec --index 1 gateway python -c \
  "import urllib.request; print(urllib.request.urlopen('http://localhost:8000/stats').read().decode())"
```

Request body:

```json
{"prompt": "...", "capabilities": ["text_generation"]}
```

What comes back:

| Field | Meaning |
|---|---|
| `response` | The answer |
| `band` | `high`, `medium` or `low` |
| `tier` | The model that wrote the answer; for a cached answer, the one that wrote it originally |
| `called_tier` | The model this request called; `null` for an exact repeat |
| `cached`, `reused` | Whether the answer came from the cache, and whether the cheap model chose it |
| `similarity` | Similarity to the closest cached prompt |
| `freshness` | The answer's label |
| `cost_usd` | What this request cost |
| `main_model_cost_usd` | What the main model alone would have cost: the yardstick for the saving |
| `mocked` | True when the models are stand-ins and the costs are estimates |
| `reason` | Why the request went where it did |

| Status | Meaning |
|---|---|
| 200 | Answered |
| 401 | Missing or unknown `x-api-key` |
| 403 | The model that would answer is not authorized for a requested capability |
| 429 | Rate limit exceeded |
| 502 | Every replica attempt failed, or the model provider did |
| 503 | No replica available, or a model not configured |

---

## Measuring the cache

All of this is free with mock models. Anything that calls a real model needs a budget, and stops before going past it.

```bash
make calibrate     # score the calibration pairs with the embedding model; suggests the cutoff
make workload      # rebuild data/replay/workload.jsonl from the pairs
make replay        # send the workload through the stack and score every answer
make reuse-eval    # how often the cheap model reuses an answer it should not
make pairs         # what generating more pairs with Claude would cost
```

**The pairs.** `data/calibration/pairs.yaml` holds 70 hand-written pairs, each a cached prompt, a new one, and whether one answer serves both. `python -m app.pairgen --budget-usd 3` has Claude write more, across 13 subject areas, into `data/calibration/generated.yaml`, to be reviewed by hand before use.

**The replay.** `app.workload` turns the pairs into a stream of requests: first asks, exact repeats, rewordings, near-misses, and questions about right now that must never come from the cache. The load driver sends them in order and scores each answer against the pairs. A replay needs an empty cache:

```bash
make down && MOCK_TIERS=true make up
python load/driver.py --replay data/replay/workload.jsonl --out replay.json
```

It reports the band mix, every wrong cache hit, the freshness labels, latency by band, and cost against sending everything to the main model. With mock models, on the shipped workload:

```
bands       high 35 (20.7%)  medium 58 (34.3%)  low 76 (45.0%)
latency     high p50 8ms p95 23ms  medium p50 334ms p95 347ms  low p50 832ms p95 846ms
from cache  79 (46.7%): 35 exact repeats, 44 reused by the cheap model
wrong hits  17 of 79 answers from the cache
cost        $0.0442, against $0.0892 for the main model alone: 50% saved
```

The mock cheap model accepts every offer, so those 17 wrong hits are the most the cache could serve. The costs are estimates over short canned answers.

**Wrong reuse, measured directly.** `app.reuse_eval` asks what the gateway would ask for every pair it would offer: the main model answers the cached prompt, then the cheap model judges the new one with that answer on offer. With mock models it shows the worst case. `python -m app.reuse_eval --live --budget-usd 2` measures the real models, reports rates with 95% intervals, and records every call under `data/measurements/`.

Runs against real models are opt-in. The cache numbers in this README come from the embedding model and from mock models.

---

## Load balancing

```bash
curl -s localhost:8000/stats | jq '{strategy, dispatched, retried, replicas: [.replicas[] | {url, requests, circuit: .circuit.state}]}'
```

Scale replicas:

```bash
docker compose up -d --scale gateway=5
```

Replicas are discovered by DNS, so no configuration changes.

---

## Capability guardrails

Each model declares what it may be asked to do in `app/manifests/haiku.yaml` and `sonnet.yaml`. Requests state the capabilities they need. A request the cheap model may not take goes to the main model, and one the main model may not take is refused before any model call:

```bash
curl -s -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"prompt":"who is Ada Lovelace?","capabilities":["file_access"]}'
# 403
```

Deny beats allow, and unlisted capabilities are denied. A cached answer is checked against the model that wrote it, so a cache hit cannot get around a denial.

---

## Testing

```bash
make test           # mock mode, no secrets; the Redis tests skip
make test-redis     # everything, against a throwaway Redis 8 on :56379
ruff check app tests load
ruff format --check app tests load
```

The tests that run the real embedding model skip until it is downloaded.

CI runs the same, then starts the stack and checks each band, the number guard, a question about right now, a denied capability, and that stopping a replica under load drops no requests.

---

## Kubernetes

`kind` runs a real Kubernetes cluster in Docker on your machine. No cloud account is involved.

Compose and the cluster both bind host port 8000, so stop Compose first.

```bash
make kind-up        # create the cluster, build images, load them onto the nodes
make k8s-apply      # secret from .env, then manifests
make k8s-keda       # install KEDA and the ScaledObject
make k8s-status
```

The same endpoints answer on the same port:

```bash
curl -s localhost:8000/readyz
curl -s -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"prompt":"What is the capital of France?"}' | jq
```

### Watching it autoscale

```bash
kubectl get pods -w                 # in one shell
make k8s-scale-demo                 # in another
```

The gateway scales from 2 pods toward 8 as load rises and back to 2 when it stops. One load-driver process is not enough to trigger it — run three in parallel:

```bash
for i in 1 2 3; do python load/driver.py --duration 150 --concurrency 40 & done; wait
```

Useful while it runs:

```bash
curl -s localhost:8000/scale-metric        # what KEDA reads
kubectl get hpa                            # current metric against target
kubectl get scaledobject
curl -s localhost:8000/stats | jq '[.replicas[] | {url, requests}]'
```

`/stats` shows the balancer discovering pods as KEDA creates them, since it resolves the headless Service each health-check cycle.

### Comparing the custom balancer against a plain Service

Both paths are deployed: `balancer` fronts the gateway pods, and `gateway-direct` is an ordinary Service over the same pods. `scripts/compare-paths.sh` drives identical load through each while killing a gateway pod abruptly, and reports failures per path.

```bash
kubectl create configmap load-driver --from-file=driver.py=load/driver.py
./scripts/compare-paths.sh
```

The load generator runs **inside** the cluster (`k8s/bench/job.yaml`), because `gateway-direct` is a ClusterIP with no host route and `kubectl port-forward` is a single-connection proxy that would become the bottleneck rather than measuring the Service.

Measured over four trials, one gateway pod deleted with `--grace-period=0 --force` partway through each run:

| Trial | Custom balancer | Plain Service |
|---|---|---|
| 1 | 0 failed / 22,534 | 4 failed / 24,350 |
| 2 | 0 failed / 25,948 | 12 failed / 23,006 |
| 3 | 0 failed / 25,995 | 24 failed / 25,975 |
| 4 | 1 failed / 34,482 | 0 failed / 60,370 |
| **total** | **1 / 108,959** | **40 / 133,701** |

A Kubernetes Service balances at L4 and has neither retry nor circuit breaking, so requests already dispatched to a failing pod surface to the client. The balancer polls `/readyz`, takes the pod out of rotation, and re-sends in flight requests to a healthy replica. Four trials is a small sample due to limited compute, so treat this as an example rather than groundtruth. 

### Tear down

```bash
make kind-down
```

---

## How this compares to standard tooling

Worth being precise about, because the honest answer is narrower than "better".

### The load balancer

Nothing in it is novel. Round-robin and least-connections are textbook, the circuit breaker is the Hystrix pattern, and retry-on-another-backend is what every reverse proxy has done for twenty years. **nginx, HAProxy, Envoy, and a service mesh such as Istio or Linkerd all do everything this does, plus TLS termination, connection pooling, outlier detection, traffic shifting, mTLS, and observability this has none of.** If you are choosing what to run in production, run one of those.

Where it measurably wins is against one specific alternative: **a bare Kubernetes Service.**

| | Kubernetes Service | This balancer |
|---|---|---|
| Layer | L4 (kube-proxy, packet level) | L7 (reads and re-sends the request) |
| Selection | random / round-robin per connection | round-robin or least-connections per request |
| Health | readiness probe removes an endpoint | polls `/readyz`, plus its own failure tracking |
| Failing backend | keeps its endpoint until the probe trips | circuit breaker takes it out immediately, half-open probe restores it |
| Request already sent to a dying pod | reaches the client as an error | retried on another replica |

Measured over four trials: **1 failed request in 108,959 through the balancer, against 40 in 133,701 through the Service.** Tail latency separated too — p95 of 55-97 ms versus baseline of 221–1391 ms, the Service spiking when it routed at a pod that was already dying. The full table is above.

That gap is real but it is not a gap against *the standard*; it is a gap against the platform primitive. The standard fix is a service mesh, which fills exactly this hole. What this project demonstrates is knowing precisely where the primitive stops and why the mesh exists — having built the missing piece rather than read about it.

### The cache

Semantic caching is not new. GPTCache, RedisVL's `SemanticCache` and the caches built into several LLM gateways embed each prompt and return the closest cached answer once similarity passes a threshold. That is the step this project measured and chose not to take: with the gateway's embedding model, a question that needs a different answer scores as high as a rewording of the same one (see [why similar prompts are not served straight from the cache](#why-similar-prompts-are-not-served-straight-from-the-cache)). A threshold high enough to stop the wrong answers lets almost no rewordings through.

So similarity here only decides who decides. An exact repeat is served outright. A similar prompt goes to the cheap model with the cached answer, and the model judges whether it fits. The number and word-order guards cover two cases embeddings cannot see at all. The freshness labels deal with the other way a cache goes wrong: serving yesterday's answer to a question about right now.

The cost is that every similar prompt still pays for a cheap-model call, and correctness rests on how reliably that model turns near-misses down. Mock mode cannot measure that; `app.reuse_eval --live` can.

---

## Deploying to a cloud cluster

Optional. Nothing in the project requires it — everything above, autoscaling included, runs locally. This is for running it on infrastructure you do not own.

**Set a billing alert before provisioning anything.** Two small nodes cost roughly $0.08/hour, so a few hours of work is well under $1, but an idle cluster left running is the way this becomes expensive.

### 1. Publish images to a registry

Cloud nodes cannot see your local Docker daemon, so `kind load` has no equivalent. CI already pushes multi-arch images to GHCR on every push to `main`; make the package public in your GitHub package settings, or create an `imagePullSecret`.

To push by hand:

```bash
OWNER=$(echo "$GITHUB_USER" | tr '[:upper:]' '[:lower:]')   # Docker rejects uppercase
echo "$GITHUB_TOKEN" | docker login ghcr.io -u "$GITHUB_USER" --password-stdin
docker buildx build --platform linux/amd64,linux/arm64 \
  -t "ghcr.io/$OWNER/ai-router:latest" --push .
```

`--platform` matters. Build only for your Apple Silicon machine and the image fails on x86 nodes with `exec format error`, which does not name the cause.

### 2. Provision a cluster

Either provider works; two nodes is enough.

```bash
# Google Cloud — zonal Standard, whose control plane is covered by the free tier
gcloud container clusters create ai-router \
  --zone us-central1-a --num-nodes 2 --machine-type e2-small
gcloud container clusters get-credentials ai-router --zone us-central1-a

# DigitalOcean
doctl kubernetes cluster create ai-router --count 2 --size s-2vcpu-2gb
```

Confirm you are pointed at the right cluster before applying anything:

```bash
kubectl config current-context
```

### 3. Point the overlay at your registry

Edit `k8s/overlays/cloud/kustomization.yaml` and replace `OWNER` with your GitHub account, lowercased.

### 4. Secrets, manifests, KEDA

```bash
make k8s-secret                          # only ANTHROPIC_API_KEY and GATEWAY_API_KEYS
kubectl apply -k k8s/overlays/cloud
helm repo add kedacore https://kedacore.github.io/charts && helm repo update
helm upgrade --install keda kedacore/keda -n keda --create-namespace --wait
kubectl apply -f k8s/keda/scaledobject.yaml
```

### 5. Verify

```bash
kubectl get svc balancer-public -w        # wait for EXTERNAL-IP
IP=$(kubectl get svc balancer-public -o jsonpath='{.status.loadBalancer.ingress[0].ip}')
curl -s "http://$IP/readyz"
curl -s -X POST "http://$IP/query" -H 'content-type: application/json' \
  -d '{"prompt":"What is the capital of France?"}'
python load/driver.py --host "http://$IP" --duration 120 --concurrency 40
```

**Set `GATEWAY_API_KEYS` before exposing anything.** The moment the balancer has a public address, your Anthropic key sits behind an internet-facing endpoint, and scanners find open endpoints quickly. The API key check and the rate limit are what stand between you and someone else's inference bill.

### 6. Tear down

```bash
kubectl delete -k k8s/overlays/cloud
gcloud container clusters delete ai-router --zone us-central1-a    # or:
doctl kubernetes cluster delete ai-router
```

Then check the billing console. A deleted cluster can leave a load balancer or disk behind, and those keep charging.

### What differs from local

| Concern | Local (`kind`) | Cloud |
|---|---|---|
| Entry point | NodePort, kind maps host 8000 | `LoadBalancer` Service, provider assigns an IP |
| Images | `kind load docker-image` | Pulled from GHCR |
| Models | Mock, from the ConfigMap | Mock, pinned by the cloud overlay; set `GATEWAY_API_KEYS` before switching to live |
| Secrets | `make k8s-secret` from `.env` | Same command, or your provider's secret manager |

Everything else — Deployments, probes, resource limits, the ConfigMap, the headless Service, and the KEDA `ScaledObject` — is shared with the local overlay and unchanged.

### Likely problems

- **`exec format error`** — the image is not multi-arch. Rebuild with `--platform`.
- **`ImagePullBackOff`** — the GHCR package is private. Make it public or add an `imagePullSecret`.
- **`OOMKilled`** — the memory limits in `k8s/base/` suit a laptop; small cloud nodes are tighter.
- **`EXTERNAL-IP` stuck at `<pending>`** — usually a quota problem. `kubectl describe svc balancer-public` says which.

## Load testing

Always run against mock mode. The driver asks the stack whether it runs real models before sending anything, and refuses unless given `--allow-live` and `--budget-usd`.

```bash
python load/driver.py --duration 20 --concurrency 12                  # new questions: the main model
python load/driver.py --duration 20 --concurrency 12 --shape similar  # one question, new numbers: the cheap model
python load/driver.py --duration 20 --concurrency 12 --shape repeat   # a fixed set: the cache
python load/driver.py --duration 20 --concurrency 12 --shape mix      # 60% repeat, 25% similar, 15% new
```

Each run prints the band every request actually took. `mix` spreads request times from a few milliseconds to most of a second, which is what separates least-connections from round-robin. One driver process can become the bottleneck; run two or three in parallel to measure the system rather than the client.

Kill a replica mid-load:

```bash
python load/driver.py --duration 20 --concurrency 12 &
sleep 7 && docker stop ai-router-gateway-2
```

`failed` should stay at 0.

---

## Repository layout

```
app/
  main.py                 FastAPI gateway
  router.py               The three bands: cache, cheap model, main model
  routing.py              Band choice, and the number and word-order guards
  cache.py                Redis vector cache, partitioned per caller
  embedding.py            Local prompt embeddings (fastembed)
  reuse.py                The cheap model's prompt when a cached answer is on offer
  freshness.py            Freshness labels and how long each is cached
  models.py               Request and response shapes
  load_balancer.py        Standalone balancer service
  balancer/               Circuit breaker, replica pool
  auth.py                 API key check and rate limiting
  guardrails.py           Capability enforcement
  stats.py                Counters behind /stats
  config.py               Environment configuration
  tiers/                  Model interface, mock models, Anthropic, registry
  manifests/              Per-model capability manifests
  calibrate.py            Scores the calibration pairs, suggests the cutoff
  workload.py             Builds the replay workload
  reuse_eval.py           Measures wrong reuse by the cheap model
  pairgen.py              Generates calibration pairs with Claude
tests/                    Test suite
load/driver.py            Load generator and replay scorer
data/calibration/         Calibration pairs
data/replay/              Replay workload
scripts/                  Demo, balancer comparison, cache memory test
models/                   Downloaded embedding model (gitignored)
k8s/
  base/                   Deployments, Services, ConfigMap, Secret
  overlays/local/         NodePort for kind
  overlays/cloud/         LoadBalancer, images from a registry
  keda/scaledobject.yaml  Autoscaling trigger
  bench/job.yaml          In-cluster load job
kind-config.yaml          Three-node local cluster
```
