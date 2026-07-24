---
name: 'Object Detection Inference API'
type: architecture-spine
purpose: build-substrate
altitude: feature
paradigm: 'litserve-native'
scope: 'Containerized object detection inference service — LitServe + ssdlite320_mobilenet_v3_large on Vertex AI'
status: final
created: '2026-07-21'
updated: '2026-07-21'
binds: [FR-1, FR-2, FR-3, FR-4, FR-5, FR-6, FR-7, FR-8, FR-9, FR-10, FR-11, FR-12, FR-13, FR-14, FR-15]
sources:
  - planning-artifacts/prds/prd-bmad-serve-test-2026-07-21/prd.md
  - planning-artifacts/briefs/brief-bmad-serve-test-2026-07-21/brief.md
companions: []
---

# Architecture Spine — Object Detection Inference API

## Design Paradigm

**LitServe-native.** The service is a single `LitAPI` subclass whose lifecycle hooks (`setup`, `decode_request`, `predict`, `encode_response`) are the top-level organizing structure. No additional framework layers. Internal concerns are factored into focused modules that the hooks delegate to.

## Invariants & Rules

### AD-1 — Module Boundary: Input Resolver

- **Binds:** FR-1, FR-2, FR-3
- **Prevents:** I/O-bound URL fetching tangled into decode_request, untestable input handling
- **Rule:** A dedicated `input_resolver` module handles base64 decoding and URL fetching. `decode_request` delegates to it and receives a `list[ResolvedInput]` where each entry is either `ImageResult(index, PIL.Image)` or `ErrorResult(index, error_type, message)`. `input_resolver` is independently testable and mockable.

### AD-2 — Module Boundary: Model Loader returns Inference Unit

- **Binds:** FR-4, FR-5, FR-10, FR-11
- **Prevents:** Architecture swap requiring changes across multiple LitAPI hooks
- **Rule:** A `model_loader` module handles GCS download, model instantiation, class-name mapping, and returns an inference unit exposing a single `__call__(images: list[PIL.Image], confidence_threshold: float) -> list[list[Detection]]` interface. `Detection` is a dataclass with `bbox: list[float]`, `label: str`, `score: float`. `setup()` calls the loader; `predict()` calls the unit. Swapping model architecture means swapping the loader — LitAPI hooks do not change.

### AD-3 — Two-Phase Batch Error Isolation

- **Binds:** FR-3, FR-9
- **Prevents:** One bad image in a batch killing GPU inference for the entire batch
- **Rule:** Phase 1 (`decode_request`): resolve all inputs via `input_resolver`, producing `list[ResolvedInput]`. Phase 2 (`predict`): only `ImageResult` entries enter the GPU batch. `encode_response` stitches results and `ErrorResult` entries back together by original input index. Both use the same `ErrorResult(index, error_type, message)` shape.

### AD-4 — Centralized Config Module

- **Binds:** all
- **Prevents:** Scattered `os.environ` reads, missing validation, inconsistent defaults
- **Rule:** A single `config` module reads all environment variables at startup, validates them, and exposes typed values. All other modules import config — no direct env var access elsewhere. Fails fast on missing/invalid required config.

### AD-5 — Caller-Supplied Request ID with Fallback

- **Binds:** FR-13
- **Prevents:** Inability to correlate logs across caller and service
- **Rule:** Caller supplies request ID via `request_id` field in JSON body. Service generates a UUID v4 if not present. Request ID is threaded through all log entries for the request lifecycle via the logging module.
- **v1 Note:** `X-Request-ID` header support is deferred to post-v1. LitServe 0.2.17 does not expose raw HTTP headers in `decode_request`. The body field + UUID v4 fallback is the v1 mechanism. Header precedence may be added via ASGI middleware when LitServe supports it or the project upgrades.

### AD-6 — Structured Logging Module

- **Binds:** FR-13
- **Prevents:** Inconsistent log formats, scattered logging calls
- **Rule:** A dedicated `log` module wraps stdlib with JSON formatting. LitAPI hooks call it at boundaries (request received, inference complete, errors). No inline print or ad-hoc logging elsewhere. All log entries include request ID.

### AD-7 — LitAPI Hooks Own Only Serialization

- **Binds:** FR-1, FR-2, FR-4, FR-5, FR-8
- **Prevents:** Business logic leaking into LitServe lifecycle hooks, making it hard to test or swap
- **Rule:** `decode_request` handles JSON parsing and delegates to `input_resolver`. `predict` delegates to the inference unit from `model_loader`. `encode_response` assembles the JSON response and stitches in error entries. No model-specific transforms, I/O, or business logic in the hooks themselves.

### AD-8 — Deployment: Single Container, No CI/CD in v1

- **Binds:** FR-14, FR-15
- **Prevents:** Divergent deployment approaches across team members
- **Rule:** One Dockerfile, manual `gcloud` deploy to Vertex AI endpoint. No CI/CD pipeline in v1. Rollback = redeploy previous container image tag. Service account with GCS read access and Vertex AI serving permissions.

```mermaid
graph TD
    LitAPI["LitAPI (hooks)"]
    Config["config"]
    IR["input_resolver"]
    ML["model_loader"]
    IU["inference_unit"]
    Log["log"]

    LitAPI --> Config
    LitAPI --> IR
    LitAPI --> ML
    LitAPI --> Log
    ML --> Config
    ML --> IU
    IR --> Config
    IR --> Log
    LitAPI --> IU
```

## Consistency Conventions

| Concern | Convention |
| --- | --- |
| Naming | Modules: `snake_case`. Classes: `PascalCase`. Env vars: `SCREAMING_SNAKE_CASE`. |
| Data formats | Bounding boxes: normalized `[0.0, 1.0]` as `[x_min, y_min, x_max, y_max]`. Confidence scores: float `[0.0, 1.0]`. |
| Error shape | `{"error": "<message>"}` with appropriate HTTP status. Batch partial failures: per-image `{"index": N, "error_type": "<type>", "error": "<message>"}` at original index position. |
| Config | All knobs via env vars, read through `config` module. Defaults: confidence threshold `0.5`, URL fetch timeout `10s`, max batch `100`, max payload `20MB`, max resolution `4096x4096`. |
| Logging | JSON to stdout. Every entry: timestamp, request_id. Request entries add: image_count, inference_time_ms, detection_count. Error entries add: error_type, message. URLs (including signed URLs with query params) logged as-is per PRD — no credential stripping in v1. |
| Auth | Vertex AI IAM only. No application-level auth. |

## Stack

| Name | Version |
| --- | --- |
| Python | 3.11 |
| PyTorch | 2.13.0 |
| TorchVision | 0.28.0 |
| LitServe | 0.2.17 |
| Base image | nvcr.io/nvidia/pytorch:26.06-py3 |
| Dependency mgmt | uv + pyproject.toml |
| Platform | Vertex AI custom container, L4 GPU |
| GCP project | clgx-imanalytics-app-sbx-7342 |
| Region | us-central1 |
| Test framework | pytest |

## Structural Seed

```text
bmad-serve-test/
  src/
    api.py            # LitAPI subclass — lifecycle hooks
    config.py          # Centralized env var config
    input_resolver.py  # Base64 decode, URL fetch
    model_loader.py    # GCS download, model + class map + inference unit
    log.py             # Structured JSON logging (named 'log' to avoid shadowing stdlib 'logging')
  tests/
    unit/              # Per-module pytest tests
    integration/       # LitServe test client tests
  Dockerfile
  pyproject.toml
```

```mermaid
graph LR
    Caller -->|"POST /predict"| LitServe
    LitServe -->|lifecycle hooks| API["api.py"]
    API -->|resolve inputs| IR["input_resolver"]
    IR -->|fetch| GCS_IMG["Image URLs / GCS"]
    API -->|inference| IU["inference_unit"]
    API -->|load model| ML["model_loader"]
    ML -->|download weights| GCS_W["GCS weights bucket"]
    API -->|log| LOG["log"]

    subgraph "Vertex AI (L4 GPU)"
        LitServe
        API
        IR
        IU
        ML
        LOG
    end
```

## Capability → Architecture Map

| Capability / FR | Lives in | Governed by |
| --- | --- | --- |
| FR-1, FR-2, FR-3 Image input | input_resolver | AD-1, AD-3 |
| FR-4 Preprocessing | model_loader (inference unit) | AD-2 |
| FR-5 Inference | model_loader (inference unit) | AD-2, AD-7 |
| FR-6 Confidence threshold | api.py (decode_request) + inference unit | AD-4 |
| FR-7 Dynamic batching | LitServe built-in | paradigm |
| FR-8 JSON response | api.py (encode_response) | AD-3, AD-7 |
| FR-9 Error responses | api.py (encode_response) | AD-3 |
| FR-10, FR-11 Weight management | model_loader | AD-2, AD-4 |
| FR-12 Health check | LitServe built-in /health | paradigm |
| FR-13 Structured logging | log module | AD-5, AD-6 |
| FR-14 Container | Dockerfile | stack, AD-8 |
| FR-15 Auth | Vertex AI IAM | convention, AD-8 |

## Deferred

- **Auto-scaling tuning** — accept Vertex AI defaults; revisit after throughput validation. Not an architectural decision until load patterns emerge.
- **Model versioning / A/B testing** — requires routing infrastructure not in v1 scope. The model_loader seam supports it when needed.
- **Caching / deduplication of URL-fetched images** — no evidence it's needed yet; input_resolver is the seam if it becomes needed.
- **Multi-GPU / multi-replica** — single L4 for v1. LitServe and Vertex AI handle scaling mechanics; no architectural decision required until cost optimization phase.
- **Monitoring dashboards** — structured logs to stdout sufficient for v1; Cloud Logging is the consumer.
- **CI/CD pipeline** — manual deploy for v1. Revisit when deploy cadence justifies automation.
- **Signed URL credential stripping in logs** — PRD says log as-is; revisit if security review flags it.
