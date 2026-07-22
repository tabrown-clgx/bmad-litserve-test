---
stepsCompleted: [step-01-validate-prerequisites, step-02-design-epics, step-03-create-stories, step-04-final-validation]
inputDocuments:
  - planning-artifacts/prds/prd-bmad-serve-test-2026-07-21/prd.md
  - planning-artifacts/architecture/architecture-bmad-serve-test-2026-07-21/ARCHITECTURE-SPINE.md
---

# bmad-serve-test - Epic Breakdown

## Overview

This document provides the complete epic and story breakdown for bmad-serve-test, decomposing the requirements from the PRD and Architecture requirements into implementable stories.

## Requirements Inventory

### Functional Requirements

FR-1: The caller can submit one or more images as base64-encoded strings in a JSON request body. Service decodes and processes valid images; returns HTTP 400 for malformed payloads.
FR-2: The caller can submit one or more image URLs (public HTTP/HTTPS or GCS signed URLs). Service fetches and processes images; returns HTTP 400 for unreachable/invalid URLs. URL fetch timeout: 10s.
FR-3: The caller can submit a batch containing a mix of base64-encoded images and URL-referenced images in a single request. Results ordered by input index.
FR-4: The service preprocesses each input image (resize to 320x320 with letterboxing/padding, normalize) preserving coordinate mapping back to original dimensions.
FR-5: The service runs SSD-MobileNetV3 inference on GPU (CUDA), returning detections with bounding boxes, class labels, and confidence scores. Detections below threshold excluded.
FR-6: The caller can specify a confidence threshold per request to filter detections. Default 0.5. Values outside [0.0, 1.0] return HTTP 400.
FR-7: LitServe aggregates concurrent requests into batches for GPU-efficient inference. Batch size configurable via MAX_BATCH_SIZE env var.
FR-8: The service returns detections as a JSON array, one entry per input image, each with bbox, label, score fields. Empty array when no detections meet threshold. Content-Type: application/json.
FR-9: Structured error responses. Partial batch failures return results for successful images and structured error entries for failed images, correlated by index.
FR-10: The service loads weight artifacts and class-name mapping file from configurable GCS path (MODEL_WEIGHTS_GCS_PATH env var) at startup. Fails to start with clear error if inaccessible/invalid.
FR-11: Weight swap requires only updating GCS path and restarting — no container rebuild. API contract remains identical.
FR-12: GET /health returns HTTP 200 when model loaded and ready; HTTP 503 during loading or on failure.
FR-13: Structured JSON logs to stdout. Request logs: timestamp, request_id, image_count, inference_time_ms, detection_count. Error logs: timestamp, request_id, error_type, message.
FR-14: Packaged as Docker container for Vertex AI custom prediction. Startup target under 60 seconds.
FR-15: Protected by Vertex AI IAM endpoint authentication. No application-level auth in v1.

### NonFunctional Requirements

NFR-1: 50 images/second sustained throughput on single NVIDIA L4 GPU.
NFR-2: p99 latency under 5 seconds per request.
NFR-3: Max image resolution 4096x4096 pixels (reject larger with HTTP 400). Max request payload 20MB. Max batch size 100 images.
NFR-4: Container cold start under 60 seconds.
NFR-5: Fail-closed — failed weight loading prevents service from accepting traffic (health check returns 503).
NFR-6: Images processed transiently, not persisted or logged.
NFR-7: Single L4 GPU per endpoint for v1. No multi-GPU cost commitments.

### Additional Requirements

- Project structure: src/ layout with api.py, config.py, input_resolver.py, model_loader.py, log.py; tests/unit/ and tests/integration/
- Stack: Python 3.11, PyTorch 2.13.0, TorchVision 0.28.0, LitServe 0.2.17, base image nvcr.io/nvidia/pytorch:26.06-py3, uv + pyproject.toml, pytest
- No CI/CD in v1: manual gcloud deploy, single Dockerfile
- Centralized config module (AD-4): all env vars read/validated in one place, fails fast on missing/invalid
- Caller-supplied request ID (AD-5): X-Request-ID header or request_id body field, fallback UUID v4
- Two-phase batch error isolation (AD-3): resolve inputs first, only valid images enter GPU batch
- Deployment target: GCP project clgx-imanalytics-app-sbx-7342, region us-central1
- Service account with GCS read access and Vertex AI serving permissions

### UX Design Requirements

N/A — machine-to-machine API, no UI.

### FR Coverage Map

| FR | Epic | Description |
|---|---|---|
| FR-1 | Epic 1 | Base64 image input |
| FR-2 | Epic 1 | URL image input |
| FR-3 | Epic 1 | Mixed input modes |
| FR-4 | Epic 1 | Preprocessing |
| FR-5 | Epic 1 | Inference execution |
| FR-6 | Epic 1 | Configurable confidence threshold |
| FR-7 | Epic 1 | Dynamic batching |
| FR-8 | Epic 1 | Structured JSON response |
| FR-9 | Epic 1 | Error responses / partial batch failures |
| FR-10 | Epic 2 | GCS weight loading |
| FR-11 | Epic 2 | Weight swap without rebuild |
| FR-12 | Epic 2 | Health check endpoint |
| FR-13 | Epic 2 | Structured logging |
| FR-14 | Epic 3 | Container packaging |
| FR-15 | Epic 3 | Vertex AI endpoint authentication |

## Epic List

### Epic 1: Core Inference Service

Pipeline services can send images (base64 or URL) to the API and receive object detection results (bounding boxes, class labels, confidence scores) as JSON — the complete inference workflow from input to response.

**FRs covered:** FR-1, FR-2, FR-3, FR-4, FR-5, FR-6, FR-7, FR-8, FR-9

### Epic 2: Model Management & Observability

ML engineers can swap model weights by changing a GCS path and restarting, and operators can monitor service health and debug issues via structured logs and health checks.

**FRs covered:** FR-10, FR-11, FR-12, FR-13

### Epic 3: Containerization & Deployment

The team can deploy the service to Vertex AI on L4 GPU with IAM authentication and validate throughput targets end-to-end.

**FRs covered:** FR-14, FR-15

---

## Epic 1: Core Inference Service

Pipeline services can send images (base64 or URL) to the API and receive object detection results (bounding boxes, class labels, confidence scores) as JSON — the complete inference workflow from input to response.

### Story 1.1: Project Scaffolding & Centralized Config

As a developer,
I want the project structure and centralized configuration module in place,
So that all subsequent modules have a validated foundation to build on.

**Acceptance Criteria:**

**Given** the project is initialized with uv + pyproject.toml
**When** dependencies are installed (PyTorch 2.13.0, TorchVision 0.28.0, LitServe 0.2.17, pytest)
**Then** the project builds without errors
**And** the directory structure matches the architectural seed: src/api.py, src/config.py, src/input_resolver.py, src/model_loader.py, src/log.py, tests/unit/, tests/integration/

**Given** environment variables are set (CONFIDENCE_THRESHOLD, URL_FETCH_TIMEOUT, MAX_BATCH_SIZE, MAX_PAYLOAD_SIZE, MAX_IMAGE_RESOLUTION)
**When** the config module loads
**Then** all values are parsed to typed Python values with defaults (confidence 0.5, timeout 10s, batch 100, payload 20MB, resolution 4096x4096)

**Given** a required environment variable is missing or invalid
**When** the config module loads
**Then** the application fails fast with a clear error message describing what is missing/invalid

**Given** the config module is loaded
**When** any other module needs configuration
**Then** it imports from config — no direct os.environ access elsewhere

### Story 1.2: Model Loader & Inference Unit

As a developer,
I want a model_loader module that loads SSD-MobileNetV3 and exposes an inference unit,
So that inference can be called through a single interface regardless of model internals.

**Acceptance Criteria:**

**Given** the service starts with valid configuration
**When** model_loader.setup() is called
**Then** ssdlite320_mobilenet_v3_large is loaded with TorchVision pretrained COCO weights
**And** the model is moved to GPU (CUDA) if available, else CPU
**And** a class-name mapping for COCO 80 classes is loaded

**Given** a list of PIL Images and a confidence threshold
**When** the inference unit is called
**Then** each image is preprocessed (resized to 320x320 with letterboxing/padding, normalized)
**And** inference runs as a batch on GPU
**And** results are postprocessed: bounding boxes mapped back to original image coordinates (normalized [0,1] as [x_min, y_min, x_max, y_max])
**And** detections below the confidence threshold are excluded
**And** a list[list[Detection]] is returned where Detection has bbox, label, score fields

**Given** an empty list of images
**When** the inference unit is called
**Then** an empty list is returned without error

### Story 1.3: Input Resolver

As a pipeline service,
I want to submit images as base64 strings or URLs in a single request,
So that I can use whichever input method is convenient without worrying about format.

**Acceptance Criteria:**

**Given** a request containing one or more valid base64-encoded images (JPEG, PNG, WebP, GIF, BMP, TIFF)
**When** input_resolver processes the request
**Then** each image is decoded to a PIL Image and returned as ImageResult(index, image)

**Given** a request containing a malformed base64 string or non-image data
**When** input_resolver processes the request
**Then** an ErrorResult(index, "invalid_image", message) is returned for that entry

**Given** a request containing valid HTTP/HTTPS or GCS signed URLs
**When** input_resolver processes the request
**Then** each image is fetched (with 10s timeout per URL_FETCH_TIMEOUT config) and returned as ImageResult(index, image)

**Given** a request containing an unreachable URL or one that returns non-image content
**When** input_resolver processes the request
**Then** an ErrorResult(index, "fetch_failed", message) is returned for that entry

**Given** a request containing a mix of base64 and URL images
**When** input_resolver processes the request
**Then** all entries are resolved and returned as list[ResolvedInput] preserving original index order

**Given** an image exceeds 4096x4096 pixels (NFR-3)
**When** input_resolver processes the request
**Then** an ErrorResult(index, "image_too_large", message) is returned for that entry

### Story 1.4: LitAPI Integration & End-to-End Inference

As a pipeline service,
I want to POST images to the /predict endpoint and receive detection results as JSON,
So that I can integrate object detection into my pipeline with a single HTTP call.

**Acceptance Criteria:**

**Given** a valid JSON request with base64 images and/or URLs, and an optional confidence_threshold field
**When** POST /predict is called
**Then** decode_request parses JSON, extracts confidence_threshold (default 0.5, reject outside [0,1] with HTTP 400), and delegates to input_resolver
**And** predict sends only ImageResult entries to the inference unit as a batch
**And** encode_response assembles a JSON array ordered by original input index
**And** each successful entry contains {"detections": [{"bbox": [...], "label": "...", "score": 0.X}, ...]}
**And** each failed entry contains {"index": N, "error_type": "...", "error": "..."}
**And** Content-Type is application/json

**Given** a batch where some images fail resolution and others succeed
**When** POST /predict is called
**Then** successful images are inferred and results returned at their original index positions
**And** failed images have structured error entries at their original index positions (FR-9, AD-3)

**Given** a confidence_threshold value outside [0.0, 1.0]
**When** POST /predict is called
**Then** HTTP 400 is returned with {"error": "confidence_threshold must be between 0.0 and 1.0"}

**Given** a request exceeds 20MB payload size (NFR-3)
**When** POST /predict is called
**Then** HTTP 400 is returned with {"error": "payload exceeds maximum size"}

**Given** a request contains more than 100 images (NFR-3)
**When** POST /predict is called
**Then** HTTP 400 is returned with {"error": "batch size exceeds maximum of 100 images"}

**Given** concurrent requests arrive
**When** LitServe processes them
**Then** dynamic batching aggregates requests transparently (FR-7) with batch size governed by MAX_BATCH_SIZE config

**Given** a caller supplies X-Request-ID header or request_id in body
**When** the request is processed
**Then** that ID is used for correlation throughout the request lifecycle (AD-5); if neither is present, a UUID v4 is generated

---

## Epic 2: Model Management & Observability

ML engineers can swap model weights by changing a GCS path and restarting, and operators can monitor service health and debug issues via structured logs and health checks.

### Story 2.1: GCS Weight Loading

As an ML engineer,
I want the service to load model weights and class-name mapping from a GCS path at startup,
So that I can update models without rebuilding the container.

**Acceptance Criteria:**

**Given** MODEL_WEIGHTS_GCS_PATH is set to a valid GCS path containing a weight artifact and class-name mapping file
**When** the service starts
**Then** model_loader downloads the weight artifact and mapping file from GCS
**And** the model is initialized with the downloaded weights
**And** class labels in detection responses correspond to the loaded mapping file

**Given** MODEL_WEIGHTS_GCS_PATH points to an inaccessible bucket or missing artifact
**When** the service starts
**Then** startup fails with a clear error message describing what went wrong (e.g., "Cannot access GCS path: ...")
**And** the service does not begin accepting traffic

**Given** the GCS path contains an invalid/corrupt weight file
**When** the service starts
**Then** startup fails with a clear error message
**And** the service does not begin accepting traffic (NFR-5, fail-closed)

**Given** MODEL_WEIGHTS_GCS_PATH is updated to a new valid path with different weights
**When** the service is restarted (no container rebuild)
**Then** the service loads and serves using the new weights (FR-11)
**And** the API request/response contract remains identical

### Story 2.2: Health Check Endpoint

As an operator,
I want a health check endpoint for Vertex AI probes,
So that the platform knows when the service is ready to accept traffic.

**Acceptance Criteria:**

**Given** the model has loaded successfully and the service is ready
**When** GET /health is called
**Then** HTTP 200 is returned

**Given** the model is still loading at startup
**When** GET /health is called
**Then** HTTP 503 is returned

**Given** model loading failed
**When** GET /health is called
**Then** HTTP 503 is returned
**And** the service never transitions to 200 until a successful restart

### Story 2.3: Structured Logging

As an operator,
I want structured JSON logs emitted to stdout,
So that I can debug issues and monitor request patterns via Cloud Logging.

**Acceptance Criteria:**

**Given** a request is received and processed successfully
**When** the request completes
**Then** a JSON log entry is emitted to stdout with: timestamp, request_id, image_count, inference_time_ms, detection_count

**Given** a request encounters an error (partial or full failure)
**When** the error occurs
**Then** a JSON log entry is emitted to stdout with: timestamp, request_id, error_type, message

**Given** the service starts up
**When** model loading begins and completes (or fails)
**Then** startup events are logged as structured JSON with timestamp and status

**Given** a caller provides X-Request-ID header or request_id body field
**When** logs are emitted for that request
**Then** the caller-supplied ID appears as request_id in all log entries

**Given** no request ID is supplied by the caller
**When** logs are emitted
**Then** a generated UUID v4 appears as request_id

**Given** the log module is implemented
**When** any module needs to log
**Then** it uses the dedicated log module — no inline print or ad-hoc logging (AD-6)

---

## Epic 3: Containerization & Deployment

The team can deploy the service to Vertex AI on L4 GPU with IAM authentication and validate throughput targets end-to-end.

### Story 3.1: Dockerfile & Container Packaging

As a developer,
I want the service packaged as a Docker container suitable for Vertex AI,
So that I can deploy it to the target environment.

**Acceptance Criteria:**

**Given** the Dockerfile uses base image nvcr.io/nvidia/pytorch:26.06-py3
**When** the container is built
**Then** all dependencies are installed via uv + pyproject.toml
**And** the src/ directory is copied into the container
**And** the container exposes the correct port for Vertex AI custom prediction

**Given** the container is started with valid environment variables (MODEL_WEIGHTS_GCS_PATH, config vars)
**When** the container runs
**Then** the service starts, loads weights from GCS, and begins serving within 60 seconds (NFR-4)

**Given** the container is started without GPU
**When** the container runs
**Then** the service falls back to CPU inference (for local testing) without crashing

**Given** the service account has GCS read access
**When** the container starts on Vertex AI
**Then** weight download from GCS succeeds

### Story 3.2: Vertex AI Deployment & Authentication

As a team lead,
I want the service deployed to Vertex AI with IAM authentication,
So that only authorized internal services can call the inference endpoint.

**Acceptance Criteria:**

**Given** the container image is pushed to Artifact Registry
**When** gcloud deploy command is run targeting project clgx-imanalytics-app-sbx-7342, region us-central1, machine type with L4 GPU
**Then** a Vertex AI endpoint is created with the container running

**Given** the endpoint is live
**When** a request is made without valid GCP credentials
**Then** the request is rejected by Vertex AI IAM

**Given** the endpoint is live
**When** a request is made with valid IAM permissions
**Then** the request reaches the service and returns detection results

**Given** the endpoint is live and under concurrent load
**When** sustained traffic of 50 images/second is sent
**Then** the service maintains throughput on a single L4 GPU (NFR-1) with p99 latency under 5 seconds (NFR-2)
