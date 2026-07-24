#!/usr/bin/env bash
# deploy.sh — Parameterized Vertex AI deployment script for bmad-serve (AD-8).
#
# Usage:
#   ./deploy/deploy.sh \
#     --project clgx-imanalytics-app-sbx-7342 \
#     --region us-central1 \
#     --repo bmad-serve-repo \
#     --tag v1 \
#     --gcs-weights gs://BUCKET/PATH \
#     [--endpoint-id EXISTING_ENDPOINT_ID]
#
# Prerequisites:
#   - gcloud CLI authenticated with appropriate permissions
#   - Artifact Registry repository already created
#   - Docker daemon running (for build/push)
#
# See deploy/README.md for full setup instructions.

set -euo pipefail

# ---------- Defaults ----------
PROJECT=""
REGION="us-central1"
REPO=""
TAG="v1"
GCS_WEIGHTS=""
ENDPOINT_ID=""
IMAGE_NAME="bmad-serve"
DISPLAY_NAME="bmad-serve"
MACHINE_TYPE="g2-standard-4"
ACCELERATOR_TYPE="NVIDIA_L4"
ACCELERATOR_COUNT=1
MIN_REPLICAS=1
MAX_REPLICAS=1
CONTAINER_PORT=8080
HEALTH_ROUTE="/health"
PREDICT_ROUTE="/predict"

# ---------- Argument Parsing ----------
usage() {
  echo "Usage: $0 --project PROJECT --repo REPO --gcs-weights GS_URI [OPTIONS]"
  echo ""
  echo "Required:"
  echo "  --project        GCP project ID"
  echo "  --repo           Artifact Registry repository name"
  echo "  --gcs-weights    GCS path to model weights (gs://...)"
  echo ""
  echo "Optional:"
  echo "  --region         GCP region (default: us-central1)"
  echo "  --tag            Image tag (default: v1)"
  echo "  --endpoint-id    Existing endpoint ID (skip endpoint creation)"
  echo "  --image-name     Container image name (default: bmad-serve)"
  echo "  --display-name   Vertex AI display name (default: bmad-serve)"
  echo "  --machine-type   Machine type (default: g2-standard-4)"
  exit 1
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --repo) REPO="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --gcs-weights) GCS_WEIGHTS="$2"; shift 2 ;;
    --endpoint-id) ENDPOINT_ID="$2"; shift 2 ;;
    --image-name) IMAGE_NAME="$2"; shift 2 ;;
    --display-name) DISPLAY_NAME="$2"; shift 2 ;;
    --machine-type) MACHINE_TYPE="$2"; shift 2 ;;
    --help|-h) usage ;;
    *) echo "Unknown argument: $1"; usage ;;
  esac
done

# ---------- Validation ----------
if [[ -z "$PROJECT" ]]; then echo "ERROR: --project is required"; usage; fi
if [[ -z "$REPO" ]]; then echo "ERROR: --repo is required"; usage; fi
if [[ -z "$GCS_WEIGHTS" ]]; then echo "ERROR: --gcs-weights is required"; usage; fi
if [[ ! "$GCS_WEIGHTS" =~ ^gs:// ]]; then echo "ERROR: --gcs-weights must start with gs://"; exit 1; fi

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/${IMAGE_NAME}:${TAG}"

echo "=== bmad-serve Vertex AI Deployment ==="
echo "Project:     $PROJECT"
echo "Region:      $REGION"
echo "Image:       $IMAGE_URI"
echo "GCS Weights: $GCS_WEIGHTS"
echo ""

# ---------- Step 1: Build container image ----------
echo ">>> Step 1: Building container image..."
docker build -t "$IMAGE_URI" .

# ---------- Step 2: Push to Artifact Registry ----------
echo ">>> Step 2: Pushing image to Artifact Registry..."
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet
docker push "$IMAGE_URI"

# ---------- Step 3: Upload model to Vertex AI ----------
echo ">>> Step 3: Uploading model to Vertex AI Model Registry..."
MODEL_ID=$(gcloud ai models upload \
  --project="$PROJECT" \
  --region="$REGION" \
  --display-name="$DISPLAY_NAME" \
  --container-image-uri="$IMAGE_URI" \
  --container-ports="$CONTAINER_PORT" \
  --container-health-route="$HEALTH_ROUTE" \
  --container-predict-route="$PREDICT_ROUTE" \
  --container-env-vars="MODEL_WEIGHTS_GCS_PATH=${GCS_WEIGHTS}" \
  --format='value(model)')

if [[ -z "$MODEL_ID" ]]; then
  echo "ERROR: Failed to capture model ID from gcloud ai models upload"; exit 1
fi
echo "Model uploaded: $MODEL_ID"

# ---------- Step 4: Create endpoint (or use existing) ----------
if [[ -z "$ENDPOINT_ID" ]]; then
  echo ">>> Step 4: Creating Vertex AI endpoint..."
  ENDPOINT_ID=$(gcloud ai endpoints create \
    --project="$PROJECT" \
    --region="$REGION" \
    --display-name="${DISPLAY_NAME}-endpoint" \
    --format='value(name)')

  if [[ -z "$ENDPOINT_ID" ]]; then
    echo "ERROR: Failed to capture endpoint ID from gcloud ai endpoints create"; exit 1
  fi
  echo "Endpoint created: $ENDPOINT_ID"
else
  echo ">>> Step 4: Using existing endpoint: $ENDPOINT_ID"
fi

# ---------- Step 5: Deploy model to endpoint ----------
echo ">>> Step 5: Deploying model to endpoint..."
gcloud ai endpoints deploy-model "$ENDPOINT_ID" \
  --project="$PROJECT" \
  --region="$REGION" \
  --model="$MODEL_ID" \
  --display-name="${DISPLAY_NAME}-${TAG}" \
  --machine-type="$MACHINE_TYPE" \
  --accelerator-type="$ACCELERATOR_TYPE" \
  --accelerator-count="$ACCELERATOR_COUNT" \
  --min-replica-count="$MIN_REPLICAS" \
  --max-replica-count="$MAX_REPLICAS" \
  --traffic-split="0=100"

echo ""
echo "=== Deployment Complete ==="
echo "Endpoint ID: $ENDPOINT_ID"
echo "Model ID:    $MODEL_ID"
echo "Image:       $IMAGE_URI"
echo ""
echo "Test with:"
echo "  curl -X POST \\
    -H \"Authorization: Bearer \$(gcloud auth print-access-token)\" \\
    -H \"Content-Type: application/json\" \\
    -d '{\"instances\": [{\"images\": [\"<base64>\"]}]}' \\
    https://${REGION}-aiplatform.googleapis.com/v1/${ENDPOINT_ID}:predict"
