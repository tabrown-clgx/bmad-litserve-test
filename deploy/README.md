# bmad-serve Deployment Guide

Deployment of bmad-serve to Vertex AI with IAM authentication (AD-8: single container, manual gcloud deploy).

## Prerequisites

1. **gcloud CLI** installed and authenticated (`gcloud auth login`)
2. **Docker** installed and running
3. **Artifact Registry** repository created (one-time setup below)
4. **Service account** configured with required permissions (below)

## One-Time Setup

### 1. Create Artifact Registry Repository

```bash
gcloud artifacts repositories create bmad-serve-repo \
  --repository-format=docker \
  --location=us-central1 \
  --project=clgx-imanalytics-app-sbx-7342
```

### 2. Service Account Permissions

The Vertex AI deployment uses a service account (the Compute Engine default SA or a custom one). It needs:

| Role | Purpose |
|------|---------|
| `roles/storage.objectViewer` | Read model weights from GCS bucket |
| `roles/aiplatform.user` | Serve predictions via Vertex AI |

**Grant roles to the default compute service account:**

```bash
PROJECT_NUMBER=$(gcloud projects describe clgx-imanalytics-app-sbx-7342 --format='value(projectNumber)')
SA_EMAIL="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

# GCS access for model weights
gcloud projects add-iam-policy-binding clgx-imanalytics-app-sbx-7342 \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectViewer"

# Vertex AI serving
gcloud projects add-iam-policy-binding clgx-imanalytics-app-sbx-7342 \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/aiplatform.user"
```

**For a custom service account (recommended for production):**

```bash
# Create dedicated SA
gcloud iam service-accounts create bmad-serve-sa \
  --display-name="bmad-serve inference SA" \
  --project=clgx-imanalytics-app-sbx-7342

SA_EMAIL="bmad-serve-sa@clgx-imanalytics-app-sbx-7342.iam.gserviceaccount.com"

# Grant roles
gcloud projects add-iam-policy-binding clgx-imanalytics-app-sbx-7342 \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/storage.objectViewer"

gcloud projects add-iam-policy-binding clgx-imanalytics-app-sbx-7342 \
  --member="serviceAccount:${SA_EMAIL}" \
  --role="roles/aiplatform.user"
```

### 3. Caller Permissions

Services or users calling the endpoint need `roles/aiplatform.user` on the project or endpoint resource:

```bash
# Grant a calling service account permission to invoke the endpoint
gcloud projects add-iam-policy-binding clgx-imanalytics-app-sbx-7342 \
  --member="serviceAccount:CALLER_SA@PROJECT.iam.gserviceaccount.com" \
  --role="roles/aiplatform.user"
```

## Deployment

Run the deployment script from the project root:

```bash
./deploy/deploy.sh \
  --project clgx-imanalytics-app-sbx-7342 \
  --region us-central1 \
  --repo bmad-serve-repo \
  --tag v1 \
  --gcs-weights gs://YOUR_BUCKET/model_weights
```

### Script Parameters

| Parameter | Required | Default | Description |
|-----------|----------|---------|-------------|
| `--project` | Yes | — | GCP project ID |
| `--repo` | Yes | — | Artifact Registry repository name |
| `--gcs-weights` | Yes | — | GCS URI to model weights (`gs://...`) |
| `--region` | No | `us-central1` | GCP region |
| `--tag` | No | `v1` | Container image tag |
| `--endpoint-id` | No | — | Use existing endpoint (skip creation) |
| `--image-name` | No | `bmad-serve` | Image name in registry |
| `--display-name` | No | `bmad-serve` | Vertex AI display name |
| `--machine-type` | No | `g2-standard-4` | VM machine type (must support L4 GPU) |

### Deployment Details

- **Machine type**: `g2-standard-4` (smallest G2 instance with NVIDIA L4 GPU)
- **Replicas**: 1 min, 1 max (single L4 per NFR-7)
- **Container port**: 8080
- **Health check**: `/health`
- **Predict route**: `/predict`

## Authentication Testing

Vertex AI endpoints are protected by IAM by default (FR-15). No application-level auth code is needed.

### Test Unauthenticated Request (Should Fail)

```bash
ENDPOINT_ID="projects/clgx-imanalytics-app-sbx-7342/locations/us-central1/endpoints/YOUR_ENDPOINT_ID"

# This should return 401/403
curl -s -o /dev/null -w "%{http_code}" \
  -X POST \
  -H "Content-Type: application/json" \
  -d '{"instances": [{"images": ["dGVzdA=="]}]}' \
  "https://us-central1-aiplatform.googleapis.com/v1/${ENDPOINT_ID}:predict"
```

Expected: HTTP 401 (Unauthorized) or 403 (Forbidden).

### Test Authenticated Request (Should Succeed)

```bash
ENDPOINT_ID="projects/clgx-imanalytics-app-sbx-7342/locations/us-central1/endpoints/YOUR_ENDPOINT_ID"

# Get access token for authenticated user/SA
TOKEN=$(gcloud auth print-access-token)

# This should return 200 with detection results
curl -s \
  -X POST \
  -H "Authorization: Bearer ${TOKEN}" \
  -H "Content-Type: application/json" \
  -d '{"instances": [{"images": ["<BASE64_ENCODED_IMAGE>"]}]}' \
  "https://us-central1-aiplatform.googleapis.com/v1/${ENDPOINT_ID}:predict"
```

Expected: HTTP 200 with JSON detection results.

### Service-to-Service Authentication

For automated callers (other GCP services):

1. Grant the calling SA `roles/aiplatform.user`
2. Use the SA's identity token or access token in the `Authorization` header
3. Example with `google-auth` Python library:

```python
from google.auth.transport.requests import Request
from google.oauth2 import service_account

credentials = service_account.Credentials.from_service_account_file(
    "path/to/sa-key.json",
    scopes=["https://www.googleapis.com/auth/cloud-platform"],
)
credentials.refresh(Request())
headers = {"Authorization": f"Bearer {credentials.token}"}
```

## Rollback

Per AD-8, rollback is achieved by redeploying a previous image tag:

```bash
./deploy/deploy.sh \
  --project clgx-imanalytics-app-sbx-7342 \
  --repo bmad-serve-repo \
  --tag v0  \
  --gcs-weights gs://YOUR_BUCKET/model_weights \
  --endpoint-id EXISTING_ENDPOINT_ID
```

## Performance Validation

See `deploy/load_test.py` for the load testing script that validates NFR-1 (50 img/s throughput) and NFR-2 (p99 < 5s latency).

```bash
python deploy/load_test.py \
  --endpoint-id YOUR_ENDPOINT_ID \
  --project clgx-imanalytics-app-sbx-7342 \
  --region us-central1 \
  --rps 50 \
  --duration 60
```
