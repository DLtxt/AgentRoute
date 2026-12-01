#!/usr/bin/env bash
# The three bands, one request each way, and an answer too current to cache.
# Expects a fresh cache -- `make down`, then `MOCK_TIERS=true make up` -- since
# a lasting answer stays cached for 30 days.
#
# In mock mode (the default) Haiku accepts every offer to reuse a cached
# answer, and the freshness labels come from a few keywords, so this shows the
# path each request takes -- not how well a real model judges either.
set -euo pipefail
HOST="${HOST:-http://localhost:8000}"

command -v jq >/dev/null || { echo "This demo needs jq: brew install jq"; exit 1; }

echo "== waiting for readiness =="
for _ in $(seq 1 30); do
  curl -sf "$HOST/readyz" >/dev/null && break
  sleep 1
done
curl -s "$HOST/readyz" | jq -c .

RESPONSES="$(mktemp)"
trap 'rm -f "$RESPONSES"' EXIT

ask() {  # step, prompt
  echo
  echo "== $1 =="
  echo "   \"$2\""
  curl -s -X POST "$HOST/query" \
    -H 'content-type: application/json' \
    -d "$(jq -nc --arg p "$2" '{prompt:$p}')" \
  | tee -a "$RESPONSES" \
  | jq '{band, tier, called_tier, cached, reused, similarity, freshness, cost_usd, reason}'
}

ask "1. new: the main model answers" "Convert 5 miles to kilometers."
if [ "$(tail -n 1 "$RESPONSES" | jq -r .band)" != "low" ]; then
  echo "   (asked in an earlier run: for a fresh cache, make down && MOCK_TIERS=true make up)"
fi
ask "2. asked again, word for word: the cached answer, no model call" \
  "convert 5 miles to kilometers"
ask "3. reworded: the cheap model sees the cached answer, and reuses it" \
  "How many kilometers are in 5 miles?"
ask "4. a different number: the cheap model writes an answer, reuse not offered" \
  "Convert 50 miles to kilometers."
ask "5. unrelated: the main model answers" "Recommend a good pasta recipe."
ask "6. about right now: labelled live, so never cached" \
  "What's the weather in Paris right now?"
ask "7. the same again: answered afresh, not from the cache" \
  "What's the weather in Paris right now?"

echo
echo "== totals =="
jq -s '{
  requests: length,
  from_cache: (map(select(.cached)) | length),
  model_calls: (map(select(.called_tier != null)) | length),
  cost_usd: (map(.cost_usd) | add)
}' "$RESPONSES"
echo "Per-replica counters, with the all-Sonnet comparison, are at GET /stats on each gateway."
