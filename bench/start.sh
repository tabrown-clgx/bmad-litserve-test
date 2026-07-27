#!/usr/bin/env bash
# bench/start.sh — Build and launch bmad container, wait for healthy.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONTAINER_NAME="${CONTAINER_NAME:-bmad-bench}"
IMAGE_NAME="${IMAGE_NAME:-bmad:bench}"
PORT="${PORT:-8081}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-180}"  # seconds — first run downloads model weights

echo "=== Building image ==="
docker build -t "$IMAGE_NAME" "$REPO_ROOT"

# Remove any leftover container from a previous run
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

echo "=== Starting container (GPU) on port $PORT ==="
docker run --gpus all -d \
  -p "${PORT}:8080" \
  --name "$CONTAINER_NAME" \
  "$IMAGE_NAME"

echo "=== Waiting for healthy (timeout ${HEALTH_TIMEOUT}s) ==="
elapsed=0
while [ "$elapsed" -lt "$HEALTH_TIMEOUT" ]; do
  if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "Server healthy after ${elapsed}s"
    echo ""
    echo "Container : $CONTAINER_NAME"
    echo "Endpoint  : http://localhost:${PORT}/predict"
    echo ""
    echo "Run:  bash bench/run.sh"
    echo "Stop: docker rm -f $CONTAINER_NAME"
    exit 0
  fi
  sleep 2
  elapsed=$((elapsed + 2))
done

echo "ERROR: server did not become healthy within ${HEALTH_TIMEOUT}s"
echo "Logs:"
docker logs --tail 40 "$CONTAINER_NAME"
exit 1
