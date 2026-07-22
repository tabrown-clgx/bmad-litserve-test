---
title: "Object Detection Inference API"
status: final
created: 2026-07-21
updated: 2026-07-21
---

# PRD: Object Detection Inference API

## 0. Document Purpose

This PRD defines the requirements for an internal containerized object detection inference API. It is intended for the engineering team building and operating the service and any downstream pipeline owners who will consume it. The product brief (`planning-artifacts/briefs/brief-bmad-serve-test-2026-07-21/brief.md`) is the upstream input; this PRD expands it into implementable requirements. Features are grouped with globally numbered FRs; assumptions are tagged inline and indexed in Section 9.

## 1. Vision

The team needs a production-grade inference endpoint for object detection before investing in model training and class customization. Without a validated serving layer, any model work risks being blocked or re-architected later.

This product delivers a containerized inference API built on LitServe and deployed to Vertex AI. It accepts images, runs SSD-MobileNetV3 detection, and returns bounding boxes, class labels, and confidence scores as JSON. The serving infrastructure — container, API contract, deployment pipeline — is the durable investment; the model and weights are swappable.

By establishing a throughput baseline of 50 images/second on a single L4 GPU with pretrained COCO weights, the team validates the architecture before committing to custom training. The API contract remains stable across model swaps, so downstream consumers integrate once.

## 2. Target User

### 2.1 Jobs To Be Done

- **Run object detection at scale.** Internal pipeline services need to send images and get back detections without managing model loading, GPU allocation, or batching logic.
- **Iterate on models without re-deploying infrastructure.** ML engineers need to swap weights (and eventually model architectures) by changing a GCS path, not rebuilding containers or changing API consumers.
- **Validate serving throughput.** The team needs to confirm the serving stack meets latency and throughput targets before investing in training.

### 2.2 Non-Users (v1)

- External customers or third-party API consumers.
- End users — no UI exists; this is a machine-to-machine API.
- ML engineers doing training — this is inference only.

## 3. Glossary

- **Inference Request** — A single API call containing one or more images for detection. May carry images as base64-encoded payloads or as URLs pointing to accessible image files.
- **Detection** — A single detected object within an image, comprising a bounding box, class label, and confidence score.
- **Bounding Box** — A rectangular region identifying a detected object, expressed as normalized coordinates in `[0.0, 1.0]` relative to image dimensions. Format: `[x_min, y_min, x_max, y_max]`.
- **Class Label** — A human-readable string from the model's class vocabulary (COCO 80 classes for v1).
- **Confidence Score** — A float in `[0.0, 1.0]` representing the model's certainty for a Detection.
- **Confidence Threshold** — A caller-supplied or default minimum Confidence Score; Detections below it are excluded from the response. `[ASSUMPTION: default threshold is 0.5]`
- **Weight Artifact** — A serialized model checkpoint file stored in GCS, loaded at container startup.
- **Dynamic Batching** — LitServe's mechanism for aggregating concurrent single-image requests into GPU-efficient batches transparently.
- **Class-Name Mapping File** — A configuration file stored alongside the Weight Artifact in GCS that maps model output indices to human-readable Class Labels. Loaded at startup; enables class vocabulary changes without code changes.

## 4. Features

### 4.1 Image Input

**Description:** The service accepts images for inference via two mechanisms: base64-encoded image data in the request body, or a URL pointing to an accessible image file. The service decodes or fetches the image, validates it, and feeds it to preprocessing. This is the entry point for every Inference Request.

**Functional Requirements:**

#### FR-1: Base64 Image Input

The caller can submit one or more images as base64-encoded strings in a JSON request body.

**Consequences (testable):**
- Service successfully decodes and processes valid images in any reasonable format (JPEG, PNG, WebP, GIF, BMP, TIFF, etc.).
- Service returns HTTP 400 with a descriptive error when base64 payload is malformed or not a decodable image format.

#### FR-2: URL Image Input

The caller can submit one or more image URLs (public or GCS signed URLs) in a JSON request body.

**Consequences (testable):**
- Service fetches and processes images from valid public HTTP/HTTPS URLs.
- Service fetches and processes images from valid GCS signed URLs.
- Service returns HTTP 400 when the URL is unreachable, times out, or returns a non-image content type.
- `[ASSUMPTION: URL fetch timeout is 10 seconds]`

#### FR-3: Mixed Input Modes

The caller can submit a batch containing a mix of base64-encoded images and URL-referenced images in a single Inference Request.

**Consequences (testable):**
- A request containing both base64 and URL images processes all images and returns Detections for each.
- Each result in the response is correlated to its input by index position. `[ASSUMPTION: results ordered by input index]`

**Feature-specific NFRs:**
- Maximum image resolution: `[ASSUMPTION: 4096x4096 pixels; larger images are rejected with HTTP 400]`
- Maximum request payload size: `[ASSUMPTION: 20 MB]`
- Maximum batch size: 100 images per request.

### 4.2 Object Detection Inference

**Description:** The core inference pipeline. Accepted images are preprocessed (resized, normalized), run through SSD-MobileNetV3, and post-processed to produce Detections. LitServe manages request handling and Dynamic Batching.

**Functional Requirements:**

#### FR-4: Preprocessing

The service preprocesses each input image to match the model's expected input format before inference.

**Consequences (testable):**
- Images of varying resolutions are resized to the model's input dimensions (320x320) without crashing.
- Preprocessing preserves aspect ratio information needed to map Bounding Boxes back to original image coordinates. `[ASSUMPTION: letterboxing or padding used, with coordinate mapping back to original dimensions]`

#### FR-5: Inference Execution

The service runs SSD-MobileNetV3 inference on preprocessed images and produces raw Detections.

**Consequences (testable):**
- Inference runs on GPU (CUDA) when available.
- Service returns Detections with Bounding Boxes, Class Labels, and Confidence Scores for each input image.
- Detections below the Confidence Threshold are excluded from the response.

#### FR-6: Configurable Confidence Threshold

The caller can specify a Confidence Threshold per request to filter Detections.

**Consequences (testable):**
- When a threshold is supplied, only Detections at or above that threshold are returned.
- When no threshold is supplied, the default Confidence Threshold is used.
- Threshold values outside `[0.0, 1.0]` return HTTP 400.

#### FR-7: Dynamic Batching

LitServe aggregates concurrent single-image requests into batches for GPU-efficient inference.

**Consequences (testable):**
- Under concurrent load, individual requests are batched transparently — callers see no API difference.
- Batch size is configurable via environment variable or configuration. `[ASSUMPTION: configured via environment variable, e.g., MAX_BATCH_SIZE]`
- Latency per request does not degrade beyond acceptable bounds as concurrency increases up to the throughput target.

### 4.3 Response Format

**Description:** The service returns a structured JSON response containing Detections for each input image, enabling downstream pipeline consumption without parsing ambiguity.

**Functional Requirements:**

#### FR-8: Structured JSON Response

The service returns Detections as a JSON array, one entry per input image.

**Consequences (testable):**
- Each image's result contains an array of Detections, each with `bbox`, `label`, and `score` fields.
- When no Detections meet the Confidence Threshold for an image, the result for that image is an empty array.
- Response Content-Type is `application/json`.

#### FR-9: Error Responses

The service returns structured error responses for invalid requests.

**Consequences (testable):**
- Errors include an HTTP status code and a JSON body with an `error` field containing a human-readable message.
- Partial failures in batch requests (e.g., one bad URL in a batch of five) return results for successful images and a structured error entry for each failed image, correlated by index.

### 4.4 Model Weight Management

**Description:** Model weights are loaded from a GCS bucket at container startup, decoupling weight updates from container image builds. This enables model iteration without redeployment of the container image.

**Functional Requirements:**

#### FR-10: GCS Weight Loading

The service loads Weight Artifacts and a class-name mapping file from a configurable GCS path at startup.

**Consequences (testable):**
- The GCS path is configurable via environment variable. `[ASSUMPTION: env var name is MODEL_WEIGHTS_GCS_PATH]`
- Service starts successfully when the GCS path contains a valid Weight Artifact and class-name mapping file.
- Service fails to start with a clear error message when the GCS path is inaccessible or contains an invalid artifact or missing mapping file.
- Class Labels in Detection responses correspond to the loaded mapping file, not hardcoded values.

#### FR-11: Weight Swap Without Rebuild

Deploying a new Weight Artifact requires only updating the GCS path configuration and restarting the service — no container rebuild.

**Consequences (testable):**
- After updating the GCS path and restarting, the service serves Detections using the new weights.
- The API contract (request/response schema) remains identical regardless of which Weight Artifact is loaded.

### 4.5 Health and Observability

**Description:** The service exposes health endpoints and logging sufficient for operational monitoring on Vertex AI.

**Functional Requirements:**

#### FR-12: Health Check Endpoint

The service exposes a health check endpoint for Vertex AI liveness and readiness probes.

**Consequences (testable):**
- `GET /health` returns HTTP 200 when the model is loaded and the service is ready to accept requests. `[ASSUMPTION: endpoint path is /health]`
- Health check returns HTTP 503 during model loading or if the model failed to load.

#### FR-13: Structured Logging

The service emits structured logs (JSON) for requests, errors, and startup events.

**Consequences (testable):**
- Each request logs: timestamp, request ID, image count, total inference time, detection count.
- Errors log: timestamp, request ID, error type, message. `[ASSUMPTION: logs go to stdout for Cloud Logging ingestion]`

### 4.6 Deployment and Authentication

**Description:** The service is containerized and deployed to Vertex AI endpoints on L4 GPU, with Vertex AI's built-in endpoint authentication.

**Functional Requirements:**

#### FR-14: Container Packaging

The service is packaged as a Docker container image suitable for Vertex AI custom prediction.

**Consequences (testable):**
- Container runs on Vertex AI's custom container runtime.
- Container starts, loads weights from GCS, and begins serving within a reasonable startup window. `[ASSUMPTION: startup target is under 60 seconds]`

#### FR-15: Vertex AI Endpoint Authentication

The service is protected by Vertex AI's built-in endpoint authentication.

**Consequences (testable):**
- Requests without valid GCP credentials are rejected.
- Requests with valid IAM permissions succeed.
- No additional application-level auth is implemented in v1.

## 5. Non-Goals (Explicit)

- **Not a model training platform.** This service does inference only; training pipelines are a separate concern.
- **Not a public-facing API.** No API key management, rate limiting for external consumers, or developer portal.
- **Not a multi-model serving platform.** v1 serves a single model per deployment. Model versioning, A/B testing, and ensemble serving are out of scope.
- **Not responsible for image upload or storage.** A separate upstream server handles image ingestion; this service receives images transiently for inference.
- **Not optimizing auto-scaling.** Vertex AI's default scaling behavior is accepted for v1. Tuning min/max replicas, scale-down delay, and traffic-splitting are deferred.

## 6. MVP Scope

### 6.1 In Scope

- Containerized LitServe inference service with SSD-MobileNetV3 (COCO pretrained)
- Base64 and URL image input
- JSON response: bounding boxes, class labels, confidence scores
- Configurable confidence threshold per request
- Dynamic batching via LitServe
- GCS-based weight loading at startup
- Health check endpoint
- Structured logging
- Vertex AI deployment on L4 GPU
- Vertex AI endpoint authentication

### 6.2 Out of Scope for MVP

- **Custom-trained models** — deferred to v2; swap weights via GCS path when ready.
- **Segmentation mask output** — future consideration; API contract may need extension.
- **API key or additional auth layers** — Vertex AI IAM is sufficient for internal use.
- **Auto-scaling tuning** — accept Vertex AI defaults; revisit after load testing.
- **Model versioning / A/B testing** — deferred; requires routing infrastructure.
- **Monitoring dashboards** — structured logs are sufficient for v1; dashboards built when operational patterns emerge. `[NOTE FOR PM: revisit if the team lacks Cloud Logging familiarity]`
- **Input image caching** — no deduplication or caching of fetched URL images.

## 7. Success Metrics

**Primary**

- **SM-1**: Throughput — sustained 50 images/second on a single L4 GPU under concurrent load. Validates FR-5, FR-7.
- **SM-2**: Deployment success — service deploys to Vertex AI, loads weights from GCS, and serves authenticated requests end-to-end. Validates FR-10, FR-14, FR-15.

**Secondary**

- **SM-3**: API stability — request/response schema unchanged after a weight swap (different COCO checkpoint). Validates FR-11.
- **SM-4**: Cold start time — container starts and is ready to serve within 60 seconds. Validates FR-14. `[ASSUMPTION: 60s target is appropriate for L4 + SSD-MobileNetV3 model size]`

**Counter-metrics (do not optimize)**

- **SM-C1**: Detection accuracy (mAP) — this is a property of the pretrained weights, not the serving layer. Optimizing accuracy is not a v1 goal; degraded accuracy after weight swap indicates a model problem, not a serving problem. Counterbalances SM-1.
- **SM-C2**: Cost per request — optimizing cost is premature before throughput is validated. Counterbalances SM-1.

## 8. Open Questions

All questions resolved during drafting — retained for audit trail:

1. p99 latency target: 5 seconds.
2. Image formats: any reasonable format accepted.
3. Max batch size: 100 images per request.
4. Class-name mapping: file loaded alongside weights from GCS.
5. Deployment target: GCP project `clgx-imanalytics-app-sbx-7342`, region `us-central-1`.
6. Batch error handling: partial success with per-image error entries.

## 9. Assumptions Index

- **A1** (§3, Bounding Box): Bounding box coordinates are normalized 0-1 relative to image dimensions.
- **A2** (§3, Confidence Threshold): Default confidence threshold is 0.5.
- **A4** (FR-2): URL fetch timeout is 10 seconds.
- **A5** (FR-3): Response results are ordered by input index position.
- **A6** (§4.1 NFR): Maximum image resolution is 4096x4096 pixels.
- **A7** (§4.1 NFR): Maximum request payload size is 20 MB.
- **A8** (FR-4): Letterboxing/padding used for preprocessing, with coordinate mapping back to original dimensions.
- **A9** (FR-7): Batch size configured via environment variable (e.g., MAX_BATCH_SIZE).
- **A11** (FR-10): Weight GCS path configured via env var MODEL_WEIGHTS_GCS_PATH.
- **A12** (FR-12): Health endpoint is at `/health`.
- **A13** (FR-13): Logs emitted to stdout for Cloud Logging ingestion.
- **A14** (FR-14): Container startup target is under 60 seconds.
- **A15** (SM-4): 60-second cold start target is appropriate for L4 + SSD-MobileNetV3.

## Cross-Cutting NFRs

- **Performance**: 50 images/second sustained throughput on a single NVIDIA L4 GPU. p99 latency target: 5 seconds per request.
- **Reliability**: Service must restart cleanly after crash. Failed weight loading must prevent the service from accepting traffic (fail-closed via health check).
- **Security**: Vertex AI IAM authentication only. No sensitive data stored; images are processed transiently and not persisted.
- **Observability**: Structured JSON logs to stdout. Request-level tracing via request ID. Health check endpoint for Vertex AI probes.

## Constraints and Guardrails

- **Cost**: Single L4 GPU per endpoint for v1. No multi-GPU or multi-replica cost commitments until throughput is validated.
- **Privacy**: Images are not logged or persisted. URLs (including signed URLs with query parameters) are logged as-is for debuggability.
- **Infrastructure**: Vertex AI custom container constraints apply (port configuration, health check protocol, IAM integration). GCP project: `clgx-imanalytics-app-sbx-7342`, region: `us-central-1`.
