---
baseline_commit: 2745842860c31a61c8875b3480dacbde16c6e724
---

# Story 3.1: Dockerfile & Container Packaging

Status: done

## Story

As a developer,
I want the service packaged as a Docker container suitable for Vertex AI,
so that I can deploy it to the target environment.

## Acceptance Criteria

1. **Given** the Dockerfile uses base image `nvcr.io/nvidia/pytorch:26.06-py3`
   **When** the container is built
   **Then** all dependencies are installed via `uv` + `pyproject.toml`
   **And** the `src/` directory is copied into the container
   **And** the container exposes port 8080 for Vertex AI custom prediction

2. **Given** the container is started with valid environment variables (`MODEL_WEIGHTS_GCS_PATH`, config vars)
   **When** the container runs
   **Then** the service starts, loads weights from GCS, and begins serving within 60 seconds (NFR-4)

3. **Given** the container is started without GPU
   **When** the container runs
   **Then** the service falls back to CPU inference (for local testing) without crashing

4. **Given** the service account has GCS read access
   **When** the container starts on Vertex AI
   **Then** weight download from GCS succeeds

## Tasks / Subtasks

- [x] Task 1: Create Dockerfile (AC: #1)
  - [x] Use base image `nvcr.io/nvidia/pytorch:26.06-py3`
  - [x] Install `uv` in the container
  - [x] Copy `pyproject.toml` and `uv.lock` (if exists), run `uv sync --frozen --no-dev`
  - [x] Copy `src/` directory
  - [x] Set `PYTHONPATH` so `from src.xxx` imports work
  - [x] EXPOSE 8080
  - [x] CMD: `python -m src.api` (matches existing `if __name__ == "__main__"` in src/api.py:182-185)
- [x] Task 2: Create `.dockerignore` (AC: #1)
  - [x] Exclude `.git`, `tests/`, `__pycache__`, `.venv`, `_bmad-output/`, `.agents/`
- [x] Task 3: Validate CPU fallback (AC: #3)
  - [x] Confirm model_loader already handles CPU fallback (it uses device param from LitServe)
  - [x] Add integration test: build container, run without `--gpus`, verify `/health` returns 200
- [x] Task 4: Validate cold start < 60s (AC: #2)
  - [x] Document how to test: time from `docker run` to `/health` returning 200
  - [x] If GCS download is slow, note this is expected and depends on model size

## Dev Notes

### Architecture Constraints

- **Base image**: `nvcr.io/nvidia/pytorch:26.06-py3` — NVIDIA NGC PyTorch container with CUDA pre-installed. Do NOT use a generic Python image.
- **Port**: Must be 8080. Vertex AI custom prediction routes traffic to container port 8080 by default. The server already binds to 8080 (`src/api.py:185`).
- **Package manager**: Use `uv` (already used in project). The base image has pip but install uv for reproducibility.
- **No multi-stage build needed**: The NGC base image is already large (~15GB); multi-stage won't meaningfully reduce size and complicates GPU driver layering.
- **Entry point**: `python -m src.api` — this triggers the `if __name__ == "__main__"` block that creates `ObjectDetectionAPI` and runs `LitServer` on port 8080.

### Environment Variables the Container Needs

All read by `src/config.py` (centralized config, AD-4):
- `MODEL_WEIGHTS_GCS_PATH` (required for production, `gs://` URI) — triggers GCS download in model_loader
- `GCS_WEIGHTS_DIR` (optional, default `/tmp/model_weights`) — local cache dir for downloaded weights
- `CONFIDENCE_THRESHOLD` (optional, default 0.5)
- `URL_FETCH_TIMEOUT` (optional, default 10)
- `MAX_BATCH_SIZE` (optional, default 100)
- `MAX_PAYLOAD_SIZE` (optional, default 20MB)
- `MAX_IMAGE_RESOLUTION` (optional, default 4096)

### Key Implementation Details

- The `src/model_loader.py` already handles GCS download via `google-cloud-storage` library. On Vertex AI, the container inherits the service account's credentials automatically (Application Default Credentials). No credential file needed in the container.
- CPU fallback: `model_loader.setup(device)` receives device from LitServe which detects CUDA availability. No special container logic needed.
- Health endpoint: already implemented at `GET /health` (Story 2.2). Container just needs to start the server.

### Action Item (from Epic 2 retro)

- "Validate gcs_weights_dir behavior under multi-worker startup before containerizing" (owner: Winston, status: open). For this story: use a single worker. Multi-worker concerns are deferred.

### What NOT to Do

- Do NOT add application-level authentication — FR-15 states IAM handles auth at Vertex AI layer
- Do NOT add health check polling/retry logic in the Dockerfile (HEALTHCHECK instruction) — Vertex AI uses its own probe config
- Do NOT install dev dependencies (`pytest`) in the production image
- Do NOT copy `tests/`, docs, or BMAD artifacts into the container
- Do NOT set `MODEL_WEIGHTS_GCS_PATH` in the Dockerfile — it must be injected at runtime

### Testing Approach

- Unit test: None needed for Dockerfile itself
- Integration test: `docker build -t bmad-serve . && docker run --rm -p 8080:8080 -e MODEL_WEIGHTS_GCS_PATH=... bmad-serve` then `curl localhost:8080/health`
- CPU-only test: same without `--gpus all` flag
- Cold start timing: `time docker run --rm -e ... bmad-serve &` then poll `/health` until 200

### Project Structure Notes

- Dockerfile goes in project root `/home/jupyter/bmad/Dockerfile`
- `.dockerignore` goes in project root `/home/jupyter/bmad/.dockerignore`
- No new Python source files needed — this story only adds Docker packaging artifacts

### References

- [Source: src/api.py:182-185] — Server entry point, port 8080
- [Source: src/config.py] — All environment variables and defaults
- [Source: src/model_loader.py] — GCS weight download logic
- [Source: pyproject.toml] — Dependencies list
- [Source: epics.md#Epic-3-Story-3.1] — Acceptance criteria
- [Source: epics.md#Additional-Requirements] — Stack: nvcr.io/nvidia/pytorch:26.06-py3, uv + pyproject.toml

### Review Findings

- [x] [Review][Patch] uv sync installs to .venv but CMD uses system Python [Dockerfile:10,20] — HIGH: fixed via UV_PROJECT_ENVIRONMENT
- [x] [Review][Patch] pip install uv has no version pin [Dockerfile:4] — MEDIUM: pinned to uv==0.7.12
- [x] [Review][Defer] Running as root in container [Dockerfile] — deferred, pre-existing (NGC base default)

## Dev Agent Record

### Agent Model Used

claude-opus-4.6

### Debug Log References

None — clean implementation, no blockers encountered.

### Completion Notes List

- Created Dockerfile using NGC PyTorch base image with uv dependency management
- Created .dockerignore excluding dev/CI artifacts
- Validated CPU fallback: model_loader.setup(device) receives device from LitServe which auto-detects CUDA; no GPU = CPU inference
- Added integration test suite (tests/integration/test_docker.py) covering CPU fallback and cold start validation
- All 119 existing unit tests pass with no regressions

### File List

- Dockerfile (new) — Multi-step container build with NGC base, uv deps, src copy
- .dockerignore (new) — Excludes .git, tests, __pycache__, .venv, _bmad-output, .agents, _bmad
- tests/integration/test_docker.py (new) — Docker integration tests for CPU fallback and cold start
