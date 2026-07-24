---
baseline_commit: 2745842860c31a61c8875b3480dacbde16c6e724
---

# Story 2.3: Structured Logging

Status: done

## Story

As an operator,
I want structured JSON logs emitted to stdout,
so that I can debug issues and monitor request patterns via Cloud Logging.

## Acceptance Criteria

1. **Given** a request is received and processed successfully,
   **When** the request completes,
   **Then** a JSON log entry is emitted to stdout with: `timestamp`, `request_id`, `image_count`, `inference_time_ms`, `detection_count`.

2. **Given** a request encounters an error (partial or full failure),
   **When** the error occurs,
   **Then** a JSON log entry is emitted to stdout with: `timestamp`, `request_id`, `error_type`, `message`.

3. **Given** the service starts up,
   **When** model loading begins and completes (or fails),
   **Then** startup events are logged as structured JSON with `timestamp` and `status`.

4. **Given** a caller provides `X-Request-ID` header or `request_id` body field,
   **When** logs are emitted for that request,
   **Then** the caller-supplied ID appears as `request_id` in all log entries.

5. **Given** no request ID is supplied by the caller,
   **When** logs are emitted,
   **Then** a generated UUID v4 appears as `request_id`.

6. **Given** the log module is implemented,
   **When** any module needs to log,
   **Then** it uses the dedicated `log` module — no inline `print` or ad-hoc logging (AD-6).

## Tasks / Subtasks

### Review Findings

- [x] [Review][Patch] Inference exceptions are not logged [src/api.py:123]
- [x] [Review][Patch] Request validation failures are not logged [src/api.py:49]
- [x] [Review][Defer] Cross-host redirects reuse the original pinned address [src/input_resolver.py:85] — deferred, pre-existing
- [x] [Review][Defer] URL inputs are resolved serially with per-input timeout [src/input_resolver.py:186] — deferred, pre-existing
- [x] [Review][Defer] Concurrent workers can overwrite shared GCS artifacts [src/model_loader.py:176] — deferred, pre-existing

- [x] Task 1: Implement the `log` module in `src/log.py` (AC: #1, #2, #3, #4, #5, #6)
  - [x] Implement `log_request(request_id, image_count, inference_time_ms, detection_count)` → emits JSON to stdout
  - [x] Implement `log_error(request_id, error_type, message)` → emits JSON to stdout
  - [x] Implement `log_startup(status, message=None)` → emits JSON to stdout (status: "loading" | "ready" | "failed")
  - [x] Each emitted entry includes `timestamp` (ISO 8601 UTC), plus its required fields
  - [x] Use `json.dumps` + `print` (or `sys.stdout.write`) — do NOT use stdlib `logging` module (avoids buffering/level complexities for structured output to stdout)

- [x] Task 2: Wire `log` calls into `src/api.py` (AC: #1, #2, #3, #4, #5)
  - [x] In `setup()`: call `log.log_startup(status="loading")` at start of setup, `log.log_startup(status="ready")` on success, `log.log_startup(status="failed", message=str(exc))` in the except block (before re-raise)
  - [x] In `decode_request()`: extract `request_id` from body (already done); ensure it is threaded into returned dict
  - [x] In `predict()`: measure `inference_time_ms` around the `self.inference_unit(...)` call using `time.perf_counter()`; compute `detection_count` as sum of detections across valid images; call `log.log_request(...)` after assembling results; call `log.log_error(...)` for each `ErrorResult` entry
  - [x] **X-Request-ID header support (AD-5 open action item)**: LitServe 0.2.17 does not expose raw headers in `decode_request`. Document this limitation in dev notes. The body `request_id` field and UUID v4 fallback are the v1 mechanism — no middleware changes needed for this story.

- [x] Task 3: Unit tests for `src/log.py` (AC: #1, #2, #3, #4, #5)
  - [x] Test `log_request`: captures stdout output, parses JSON, asserts all required fields present with correct values
  - [x] Test `log_error`: captures stdout output, parses JSON, asserts all required fields
  - [x] Test `log_startup`: for each status value ("loading", "ready", "failed"), assert timestamp and status in output
  - [x] Use `capsys` (pytest) or `io.StringIO` with `contextlib.redirect_stdout` to capture output

- [x] Task 4: Unit tests for logging integration in `src/api.py` (AC: #1, #2, #3)
  - [x] Test: `setup()` calls `log.log_startup("loading")` then `log.log_startup("ready")` on success
  - [x] Test: `setup()` calls `log.log_startup("failed", ...)` when `model_setup` raises
  - [x] Test: `predict()` calls `log.log_request(...)` with correct fields after successful inference
  - [x] Test: `predict()` calls `log.log_error(...)` for each ErrorResult entry
  - [x] Use `unittest.mock.patch("src.api.log")` to mock the log module in api tests

- [x] Task 5: Verify no inline `print` / `logging` calls remain across `src/` (AC: #6)
  - [x] Grep `src/` for `print(` and `import logging` / `logging.` — either fix or confirm they are pre-existing and note in completion notes

## Dev Notes

### Key Design: log module implementation

The `src/log.py` stub currently contains only a TODO comment. This story fills it in.

**Design constraints from AD-6:**
- All log entries go to stdout as JSON (one JSON object per line, newline-delimited)
- Every entry includes `timestamp` (ISO 8601 UTC) and `request_id`
- Request-completion entries add: `image_count`, `inference_time_ms`, `detection_count`
- Error entries add: `error_type`, `message`
- Startup entries add: `status` (and optionally `message`)
- No stdlib `logging` module — use `json.dumps` + `print` to stdout directly to avoid buffering/level surprises in container stdout

**Recommended implementation pattern:**

```python
import json
import sys
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def log_request(request_id: str, image_count: int, inference_time_ms: float, detection_count: int) -> None:
    print(json.dumps({
        "timestamp": _now(),
        "request_id": request_id,
        "image_count": image_count,
        "inference_time_ms": round(inference_time_ms, 3),
        "detection_count": detection_count,
    }), flush=True)


def log_error(request_id: str, error_type: str, message: str) -> None:
    print(json.dumps({
        "timestamp": _now(),
        "request_id": request_id,
        "error_type": error_type,
        "message": message,
    }), flush=True)


def log_startup(status: str, message: str | None = None) -> None:
    entry: dict = {"timestamp": _now(), "status": status}
    if message is not None:
        entry["message"] = message
    print(json.dumps(entry), flush=True)
```

### Wiring into api.py

**setup() changes** — add log calls around existing logic:

```python
def setup(self, device: str) -> None:
    log.log_startup(status="loading")
    try:
        self.inference_unit: InferenceUnit = model_setup(device)
        self._device = device
        self._model_ready = True
        log.log_startup(status="ready")
    except Exception as exc:
        self._model_failed = True
        log.log_startup(status="failed", message=str(exc))
        raise
```

**predict() changes** — time inference and log result per decoded item:

```python
import time
# inside the for decoded in decoded_batch loop, around self.inference_unit call:
t0 = time.perf_counter()
detections_list = self.inference_unit(valid_images, confidence_threshold)
inference_time_ms = (time.perf_counter() - t0) * 1000

# after assembling result_map:
detection_count = sum(
    len(result_map[i].get("detections", [])) for i in valid_indices
)
log.log_request(
    request_id=decoded["request_id"],
    image_count=len(resolved),
    inference_time_ms=inference_time_ms,
    detection_count=detection_count,
)

# for each ErrorResult:
for err in error_entries.values():
    log.log_error(
        request_id=decoded["request_id"],
        error_type=err["error_type"],
        message=err["error"],
    )
```

Note: when `valid_images` is empty, skip the inference timer and log 0ms / 0 detections, but still emit `log_request` so every request produces a log entry.

### X-Request-ID Header (Open Action Item)

The open action item from Epic 1 retro asks to "decide the X-Request-ID middleware approach for header precedence." LitServe 0.2.17 does not expose raw HTTP headers inside `decode_request`. Therefore:

- **v1 decision**: body `request_id` field takes precedence, with UUID v4 fallback. Header support requires a LitServe middleware or custom ASGI wrapper — deferred.
- **Document this limitation** in completion notes; add a deferred-work entry if desired.
- No changes to `decode_request` needed for this story beyond what already exists.

### Architecture Compliance

- **AD-5**: Caller `request_id` from body (header not accessible in LitServe 0.2.17); UUID v4 fallback — already implemented in `decode_request`, just needs to be threaded into log calls.
- **AD-6**: All logging through `log` module; no `print`/`logging` inline in other modules.
- **AD-4**: No new env vars introduced.
- **FR-13**: All 5 log fields for request entries; all 4 for error entries; startup events logged.

### Files to Create/Modify

| File | Action | Reason |
|------|--------|--------|
| `src/log.py` | **REPLACE** stub with implementation | Currently a single TODO comment |
| `src/api.py` | **MODIFY** | Add `import log`, `import time`; wire log calls in `setup()` and `predict()` |
| `tests/unit/test_log.py` | **CREATE** | Unit tests for `log` module |
| `tests/unit/test_api.py` | **MODIFY** | Add tests for log calls in `setup()` and `predict()` |

### Current state of src/log.py

```python
"""Structured JSON logging module."""

# TODO: Implement in Story 2.3
```

Replace entirely — no existing logic to preserve.

### Current state of src/api.py setup() and predict() (must preserve)

`setup()` currently:
```python
def setup(self, device: str) -> None:
    log.log_startup(status="loading")
    try:
        self.inference_unit: InferenceUnit = model_setup(device)
        self._device = device
        self._model_ready = True
    except Exception:
        self._model_failed = True
        raise
```
Wait — the actual current code (from Story 2.2 implementation) is:
```python
def setup(self, device: str) -> None:
    """Load model and store inference unit (AC: #1)."""
    self.inference_unit: InferenceUnit = model_setup(device)
    self._device = device
```
Check `src/api.py` before implementing — it may or may not have the `_model_ready`/`_model_failed` state from Story 2.2. The dev agent record for 2.2 says those fields were added. Read the actual file before writing.

`predict()` currently loops over `decoded_batch`, separates `ImageResult`/`ErrorResult`, calls `self.inference_unit(valid_images, confidence_threshold)`, and assembles `result_map`. Timing wraps only the `self.inference_unit(...)` call. Preserve all existing logic.

### Test Patterns from Prior Stories

- Unit tests: `unittest.mock.patch` for mocking dependencies; fixtures via `@pytest.fixture`
- Mock the log module in api tests: `@patch("src.api.log")` → assert `mock_log.log_request.called`
- Capture stdout in log unit tests: `capsys.readouterr()` (pytest built-in) or `io.StringIO` redirect
- 110 tests currently passing (as of Story 2.2) — must not regress any

### Prior Story Intelligence (from Story 2.2 dev record)

- Story 2.2 added `_model_ready: bool` and `_model_failed: bool` to `ObjectDetectionAPI.__init__`, and wrapped `setup()` in try/except. Verify actual current state of `src/api.py` before modifying.
- `health()` was overridden to return `self._model_ready and not self._model_failed`.
- Review findings from 2.2 included a patch that model loading ignores LitServe's selected device — `model_setup(device)` call pattern was fixed.
- 110 tests passing post-2.2. The full test suite is the regression baseline.

### References

- FR-13: Structured JSON logs to stdout [Source: `_bmad-output/planning-artifacts/epics.md` § Requirements Inventory]
- AD-5: Caller-supplied request ID with fallback [Source: `_bmad-output/planning-artifacts/architecture/architecture-bmad-serve-test-2026-07-21/ARCHITECTURE-SPINE.md` § AD-5]
- AD-6: Structured Logging Module — no inline print or ad-hoc logging [Source: `_bmad-output/planning-artifacts/architecture/architecture-bmad-serve-test-2026-07-21/ARCHITECTURE-SPINE.md` § AD-6]
- AD-4: Centralized Config Module — no new env vars without going through config [Source: same § AD-4]
- Consistency Conventions — logging format [Source: same § Consistency Conventions]
- Story 2.2 Dev Record — 110 tests baseline, files modified [Source: `_bmad-output/implementation-artifacts/2-2-health-check-endpoint.md`]
- Open action item: X-Request-ID middleware decision before 2.3 logging [Source: `_bmad-output/implementation-artifacts/sprint-status.yaml` § action_items]

## Dev Agent Record

### Agent Model Used

claude-opus-4.6 (github-copilot)

### Debug Log References

_none_

### Completion Notes List

- Implemented `src/log.py` with three functions: `log_request`, `log_error`, `log_startup` — all emit newline-delimited JSON to stdout using `json.dumps` + `print(flush=True)`, no stdlib `logging`.
- Wired `log.log_startup` into `api.py setup()` with try/except for loading/ready/failed lifecycle.
- Wired `log.log_request` and `log.log_error` into `api.py predict()` with `time.perf_counter()` timing around inference.
- X-Request-ID header: confirmed LitServe 0.2.17 does not expose headers in `decode_request`. Body `request_id` + UUID v4 fallback is the v1 mechanism. Header support deferred.
- Grepped `src/` for `print(` and `logging` — only `src/log.py` uses `print()`. AD-6 compliant.
- 10 new unit tests for `src/log.py`, 6 new tests for api logging integration. Total: 125 tests, all passing, zero regressions.

### File List

- `src/log.py` — REPLACED stub with full implementation
- `src/api.py` — MODIFIED: added `import time`, `from src import log`; added try/except + log calls in `setup()`; added timing + `log.log_request`/`log.log_error` in `predict()`
- `tests/unit/test_log.py` — CREATED: 10 unit tests for log module
- `tests/unit/test_api.py` — MODIFIED: added 6 tests (TestSetupLogging, TestPredictLogging)

### Change Log

- 2026-07-22: Implemented Story 2.3 — Structured JSON logging module and API integration. 16 new tests added (125 total).
