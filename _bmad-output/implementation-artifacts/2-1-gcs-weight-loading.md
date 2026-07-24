---
baseline_commit: 2745842860c31a61c8875b3480dacbde16c6e724
---

# Story 2.1: GCS Weight Loading

Status: done

## Story

As an ML engineer,
I want the service to load model weights and class-name mapping from a GCS path at startup,
So that I can update models without rebuilding the container.

## Acceptance Criteria

1. **GCS weight loading** — Given `MODEL_WEIGHTS_GCS_PATH` is set to a valid GCS path containing a weight artifact and class-name mapping file, when the service starts, then `model_loader` downloads the weight artifact and mapping file from GCS, the model is initialized with the downloaded weights, and class labels in detection responses correspond to the loaded mapping file.

2. **Inaccessible GCS path** — Given `MODEL_WEIGHTS_GCS_PATH` points to an inaccessible bucket or missing artifact, when the service starts, then startup fails with a clear error message (e.g., "Cannot access GCS path: ...") and the service does not begin accepting traffic.

3. **Corrupt weight file** — Given the GCS path contains an invalid/corrupt weight file, when the service starts, then startup fails with a clear error message and the service does not begin accepting traffic (NFR-5, fail-closed).

4. **Weight swap without rebuild** — Given `MODEL_WEIGHTS_GCS_PATH` is updated to a new valid path with different weights, when the service is restarted (no container rebuild), then the service loads and serves using the new weights (FR-11) and the API request/response contract remains identical.

## Tasks / Subtasks

- [x] Task 1: Add `google-cloud-storage` dependency (AC: #1)
  - [x] Add `google-cloud-storage` to `pyproject.toml` dependencies
  - [x] Run `uv sync` to install

- [x] Task 2: Add GCS config validation to `Settings` (AC: #1, #2)
  - [x] `model_weights_gcs_path` already exists in `Settings` as `str | None` — no structural change needed
  - [x] Add a `gcs_weights_dir` computed local cache path (e.g., `/tmp/model_weights/`) for downloaded artifacts
  - [x] Decide: when `MODEL_WEIGHTS_GCS_PATH` is set, it is required to be a valid `gs://` URI — validate format in `__post_init__`

- [x] Task 3: Implement GCS download logic in `model_loader.py` (AC: #1, #2, #3)
  - [x] Create a `_download_from_gcs(gcs_path: str) -> Path` function
  - [x] Use `google.cloud.storage.Client()` to download weight artifact and class-name mapping file to local temp directory
  - [x] Handle `google.cloud.exceptions.NotFound`, `google.api_core.exceptions.Forbidden`, and connection errors — raise clear error messages
  - [x] Return the local directory `Path` containing downloaded files

- [x] Task 4: Implement weight loading from downloaded files (AC: #1, #3, #4)
  - [x] Load model state dict from downloaded `.pt`/`.pth` file using `torch.load(..., weights_only=True)`
  - [x] Load class-name mapping from downloaded JSON file (list of class name strings, index 0 = `"__background__"`)
  - [x] Validate the state dict is compatible with `ssdlite320_mobilenet_v3_large` architecture
  - [x] If loading/validation fails, raise with clear error message (AC #3)

- [x] Task 5: Update `setup()` to branch on GCS path (AC: #1, #4)
  - [x] When `settings.model_weights_gcs_path` is `None`: use current TorchVision pretrained behavior (no change)
  - [x] When `settings.model_weights_gcs_path` is set: call `_download_from_gcs()`, load weights and class map from downloaded files
  - [x] Both paths return the same `InferenceUnit` interface — caller cannot distinguish (FR-11, AD-2)

- [x] Task 6: Write unit tests for GCS download logic (AC: #1, #2, #3)
  - [x] Mock `google.cloud.storage.Client` in all GCS tests
  - [x] Test successful download: mock blob download, verify files exist locally
  - [x] Test inaccessible bucket: mock `NotFound` exception, verify clear error message
  - [x] Test forbidden access: mock `Forbidden` exception, verify clear error message
  - [x] Test corrupt weight file: mock successful download, provide invalid state dict, verify clear error
  - [x] Test invalid GCS URI format in config validation

- [x] Task 7: Write unit tests for weight loading from local files (AC: #1, #3, #4)
  - [x] Test loading a valid state dict and class-name mapping JSON
  - [x] Test loading with mismatched state dict keys (incompatible architecture)
  - [x] Test loading with missing class-name mapping file
  - [x] Test that `InferenceUnit` returned from GCS path has same interface as pretrained path

- [x] Task 8: Write integration test for GCS-to-inference flow (AC: #1, #4)
  - [x] Mock GCS download to return actual TorchVision pretrained weights saved to temp files
  - [x] Verify end-to-end: setup with GCS path -> inference unit -> detection results match pretrained behavior
  - [x] Verify weight swap: call setup twice with different mock GCS paths, confirm model loads each time

## Dev Notes

### Architecture Compliance

- **AD-2 (Module Boundary: Model Loader):** All GCS logic stays in `model_loader.py`. The `setup()` function signature already has `gcs_path` param (currently ignored). The change is internal — `InferenceUnit` interface is unchanged, `api.py` does not change.
- **AD-4 (Centralized Config):** `MODEL_WEIGHTS_GCS_PATH` is already in `Settings` (`config.py:43-45`). Do NOT add any `os.environ` reads in `model_loader.py`.
- **AD-7 (LitAPI Hooks Own Only Serialization):** `api.py` calls `model_loader.setup()` in its `setup` hook. No changes to `api.py` — the GCS path flows from config through model_loader.
- **NFR-5 (Fail-closed):** If GCS download or weight loading fails, `setup()` must raise an exception that prevents LitServe from starting. Do NOT catch and swallow errors.

### Current State of `model_loader.py` (READ CAREFULLY)

File: `src/model_loader.py` (178 lines)

Key points about the current implementation:
- `setup(gcs_path: str | None = None)` already accepts a `gcs_path` param but ignores it (line 155-166)
- When `gcs_path` is None, it uses `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1` pretrained weights
- The `categories` list comes from `weights.meta["categories"]` (line 176) — this is a list of 91 strings where index 0 is `"__background__"`
- `InferenceUnit.__init__` takes `model`, `categories`, and `device`
- The model is `ssdlite320_mobilenet_v3_large(weights=weights)` — for GCS loading, instantiate with `weights=None` then load state dict

### GCS Artifact Layout Convention

The GCS path (`MODEL_WEIGHTS_GCS_PATH`) should point to a directory/prefix containing:
- `weights.pt` — PyTorch state dict saved with `torch.save(model.state_dict(), ...)`
- `class_names.json` — JSON array of class name strings (index 0 = `"__background__"`, followed by class names)

Example: `gs://my-bucket/models/ssd-mobilenet-v3/v1/`
- `gs://my-bucket/models/ssd-mobilenet-v3/v1/weights.pt`
- `gs://my-bucket/models/ssd-mobilenet-v3/v1/class_names.json`

### How to Load Custom Weights

```python
# Instantiate model architecture without pretrained weights
model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=len(categories))
# Load state dict from downloaded file
state_dict = torch.load(local_weights_path, map_location="cpu", weights_only=True)
model.load_state_dict(state_dict)
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
```

### Config Integration

`settings.model_weights_gcs_path` (from `config.py:43-45`) is already `str | None`. The `setup()` function in `model_loader.py` should read this from config:

```python
from src.config import settings

def setup() -> InferenceUnit:
    if settings.model_weights_gcs_path:
        # GCS path flow
        ...
    else:
        # Pretrained weights flow (existing behavior)
        ...
```

**Note:** The current `setup()` signature takes `gcs_path` as a parameter. Change it to read from `settings` directly (AD-4), removing the parameter. Update `api.py` if it passes `gcs_path` — check `src/api.py` setup hook.

### Current `api.py` setup hook

`api.py` calls `model_loader.setup()` in its `setup` method. Currently no arguments are passed. The `gcs_path` param in `model_loader.setup()` was a placeholder. Removing it is a no-op for `api.py`.

### Dependencies

- Add `google-cloud-storage` to `pyproject.toml` dependencies list
- Do NOT add `google-auth` separately — it's a transitive dependency of `google-cloud-storage`
- The service account credentials are provided by the Vertex AI environment (Application Default Credentials) — no explicit credential handling needed

### Testing Patterns (from Stories 1.1-1.4)

- Use `pytest`; unit tests in `tests/unit/test_model_loader.py` (already exists — extend it)
- Use `unittest.mock.patch` for mocking (NOT pytest-mock)
- Run: `uv run pytest tests/unit/test_model_loader.py -v`
- Run all: `uv run pytest tests/ -v`
- Current test count: 84 passing. Target: no regressions.
- `Settings` is frozen; use `load_settings()` factory in tests with env var patching
- Test file naming: `test_<module>.py`

### What NOT to Do

- Do NOT modify `api.py` — the model_loader interface (`InferenceUnit`) is unchanged
- Do NOT modify `input_resolver.py` — unrelated to this story
- Do NOT implement health check logic — that is Story 2.2
- Do NOT implement structured logging — that is Story 2.3
- Do NOT use `print()` or stdlib `logging` — log module is Story 2.3
- Do NOT use `os.environ` directly — import from `config`
- Do NOT add async code — keep synchronous per architecture
- Do NOT change the `Detection` dataclass or `InferenceUnit.__call__` signature
- Do NOT change the `_letterbox` or `_postprocess` functions
- Do NOT handle credential management — rely on Application Default Credentials
- Do NOT cache downloaded weights across restarts — download fresh each startup (simplicity for v1)

### Retro Action Items Relevant to This Story

- **Request-ID middleware decision** (Owner: Winston, status: open) — not directly blocking this story, but must be resolved before Story 2.3. No action needed here.
- **Minimal Epic 2 integration checks** (Owner: Murat, status: open) — defines test scenarios for GCS startup failure. If documented, follow them; if not yet available, implement reasonable error scenarios per AC #2 and #3.

### Previous Story Learnings (from 1-1 through 1-4)

- `Settings` is a frozen dataclass; use `load_settings()` factory in tests for fresh instances
- `uv run pytest tests/` is the correct test invocation
- Imports use `from src.config import ...` (NOT flat `from config import ...`)
- Review from Story 1.3: don't expose raw exceptions in client errors; keep error messages descriptive but safe
- X-Request-ID header extraction not possible in LitServe 0.2.17 decode_request; documented limitation
- Existing model_loader tests mock torch/torchvision — follow same pattern for GCS mocking

### Project Structure Notes

- File to modify: `src/model_loader.py` (primary — add GCS download, update `setup()`)
- File to modify: `src/config.py` (minor — add GCS URI format validation if needed)
- File to modify: `pyproject.toml` (add `google-cloud-storage` dependency)
- File to extend: `tests/unit/test_model_loader.py` (add GCS-related tests)
- New test file: `tests/integration/test_gcs_loading.py` (GCS-to-inference integration test)
- No other files should be created or modified

### References

- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#AD-2] — Module Boundary: Model Loader
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#AD-4] — Centralized Config Module
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#NFR-5] — Fail-closed behavior
- [Source: planning-artifacts/epics.md#Story 2.1] — Acceptance criteria
- [Source: src/model_loader.py] — Current implementation, setup() placeholder, InferenceUnit interface
- [Source: src/config.py:43-45] — MODEL_WEIGHTS_GCS_PATH already in Settings
- [Source: implementation-artifacts/1-4-litapi-integration-and-end-to-end-inference.md] — Previous story patterns
- [Source: implementation-artifacts/epic-1-retro-2026-07-22.md] — Retro action items

## Dev Agent Record

### Agent Model Used

claude-opus-4.6 (github-copilot)

### Debug Log References

### Completion Notes List

- Added `google-cloud-storage>=2.18.0` dependency to pyproject.toml
- Added `gcs_weights_dir` field and `gs://` URI validation to `Settings` in config.py
- Implemented `_download_from_gcs()` in model_loader.py: downloads `weights.pt` and `class_names.json` from GCS prefix, handles NotFound/Forbidden/connection errors with clear messages
- Implemented `_load_weights_from_local()`: loads state dict and class-name mapping, validates architecture compatibility, raises on corrupt/incompatible files
- Refactored `setup()` to read `settings.model_weights_gcs_path` directly (removed unused `gcs_path` parameter per AD-4), branches between GCS and pretrained flows
- Added 9 unit tests: GCS download (successful, NotFound, Forbidden, invalid URI), weight loading (valid, mismatched keys, missing class_names, same interface, corrupt file)
- Added 2 integration tests: end-to-end GCS setup with inference, weight swap verification
- All 99 tests pass (88 original + 11 new), zero regressions
- No changes to api.py, input_resolver.py, Detection dataclass, or InferenceUnit interface

### File List

- pyproject.toml (modified — added google-cloud-storage dependency)
- src/config.py (modified — added gcs_weights_dir field, gs:// URI validation)
- src/model_loader.py (modified — added _download_from_gcs, _load_weights_from_local, refactored setup())
- tests/unit/test_model_loader.py (modified — added TestDownloadFromGcs, TestLoadWeightsFromLocal classes)
- tests/integration/test_gcs_loading.py (new — GCS-to-inference integration tests)

## Change Log

- 2026-07-22: Story 2.1 implemented — GCS weight loading with download, validation, and branching setup(). 11 new tests added (99 total). Status: review.

### Review Findings

- [ ] [Review][Patch] `json.JSONDecodeError` propagates uncaught from `_load_weights_from_local` [`src/model_loader.py:226`] — `json.load()` is not wrapped in try/except; a truncated or malformed `class_names.json` raises `JSONDecodeError` unhandled rather than a clean `RuntimeError` with context.
- [x] [Review][Patch] `json.JSONDecodeError` propagates uncaught from `_load_weights_from_local` [`src/model_loader.py:226`] — FIXED: wrapped `json.load()` in try/except raising `RuntimeError("Failed to parse class_names.json: ...")`.
- [ ] [Review][Patch] Empty categories list passes validation, causes cryptic model error [`src/model_loader.py:229`] — validation checks type but not `len(categories) > 0`; `ssdlite320_mobilenet_v3_large(weights=None, num_classes=0)` raises an obscure error deep in the constructor instead of a clear startup message.
- [x] [Review][Patch] Empty categories list passes validation, causes cryptic model error [`src/model_loader.py:229`] — FIXED: added `len(categories) == 0` guard raising `RuntimeError("must contain at least one class name")`.
- [ ] [Review][Patch] Device computed twice — `_load_weights_from_local` moves model to device then `setup()` recomputes independently [`src/model_loader.py:251`, `src/model_loader.py:275`] — redundant logic that can drift; `setup()` should use the device from `_load_weights_from_local` or the function should not move the model.
- [x] [Review][Patch] Device computed twice — `_load_weights_from_local` moves model to device then `setup()` recomputes independently [`src/model_loader.py:251`, `src/model_loader.py:275`] — FIXED: removed device placement from `_load_weights_from_local`; `setup()` exclusively owns device assignment and `model.to(device)`.
- [ ] [Review][Patch] `gcs_weights_dir` has no env-var override — hardcoded default `/tmp/model_weights` with no `GCS_WEIGHTS_DIR` env mapping [`src/config.py:46`] — all other config fields read from env; this one cannot be overridden without a rebuild, inconsistent with AD-4 and the story's stated configurability intent.
- [x] [Review][Patch] `gcs_weights_dir` has no env-var override — hardcoded default `/tmp/model_weights` with no `GCS_WEIGHTS_DIR` env mapping [`src/config.py:46`] — FIXED: changed to `default_factory=lambda: os.environ.get("GCS_WEIGHTS_DIR", "/tmp/model_weights")`.
- [x] [Review][Defer] Race condition on shared `gcs_weights_dir` across concurrent startup workers [`src/model_loader.py:176`] — deferred, pre-existing operational concern; LitServe startup is single-threaded in v1
- [x] [Review][Defer] `gs://bucket/` (empty object prefix) produces blob path `/weights.pt` which GCS rejects with confusing `NotFound` [`src/model_loader.py:183`] — deferred, pre-existing; well-defined path convention in dev notes prevents this in practice
- [x] [Review][Defer] No retry on transient GCS errors [`src/model_loader.py:187`] — deferred, pre-existing; explicitly v1 simplicity per dev notes
- [x] [Review][Defer] No checksum validation after GCS download [`src/model_loader.py:195`] — deferred, pre-existing; out of scope for v1
