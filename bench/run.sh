#!/usr/bin/env bash
# bench/run.sh — Benchmark bmad /predict with hey. Configurable via env vars.
set -euo pipefail

# ─── Config ───────────────────────────────────────────────────────────────────
CONCURRENCY="${CONCURRENCY:-50}"       # parallel workers
REQUESTS="${REQUESTS:-200}"            # total requests (ignored if DURATION set)
DURATION="${DURATION:-30s}"            # set e.g. "30s" to run for time instead
PORT="${PORT:-8081}"
URL="http://localhost:${PORT}/predict"
IMAGE="${IMAGE:-$(dirname "$0")/people-pets.jpg}"
# ──────────────────────────────────────────────────────────────────────────────

BENCH_DIR="$(cd "$(dirname "$0")" && pwd)"
PAYLOAD_FILE="${BENCH_DIR}/.payload.json"
HEY_BIN="${BENCH_DIR}/.hey"

# ─── Install hey if needed ────────────────────────────────────────────────────
if [ ! -x "$HEY_BIN" ]; then
  echo "=== Installing hey ==="
  curl -sfL https://storage.googleapis.com/hey-releases/hey_linux_amd64 -o "$HEY_BIN"
  chmod +x "$HEY_BIN"
fi

# ─── Build JSON payload ──────────────────────────────────────────────────────
echo "=== Encoding $(basename "$IMAGE") ==="
B64=$(base64 -w0 "$IMAGE")
printf '{"images":["%s"]}' "$B64" > "$PAYLOAD_FILE"
PAYLOAD_KB=$(( $(stat -c%s "$PAYLOAD_FILE") / 1024 ))
echo "Payload: ${PAYLOAD_KB} KB"

# ─── Quick smoke test ────────────────────────────────────────────────────────
echo "=== Smoke test ==="
STATUS=$(curl -sf -o /dev/null -w "%{http_code}" -X POST \
  -H "Content-Type: application/json" \
  -d @"$PAYLOAD_FILE" "$URL")
if [ "$STATUS" != "200" ]; then
  echo "ERROR: smoke test returned HTTP $STATUS"
  exit 1
fi
echo "OK (HTTP $STATUS)"

# ─── Run benchmark ───────────────────────────────────────────────────────────
echo ""
echo "=== Benchmark ==="
echo "Concurrency : $CONCURRENCY"
if [ -n "$DURATION" ]; then
  echo "Duration    : $DURATION"
  "$HEY_BIN" -c "$CONCURRENCY" -z "$DURATION" \
    -m POST -T "application/json" -D "$PAYLOAD_FILE" "$URL"
else
  echo "Requests    : $REQUESTS"
  "$HEY_BIN" -c "$CONCURRENCY" -n "$REQUESTS" \
    -m POST -T "application/json" -D "$PAYLOAD_FILE" "$URL"
fi

# ─── Cleanup temp files ─────────────────────────────────────────────────────
rm -f "$PAYLOAD_FILE"
