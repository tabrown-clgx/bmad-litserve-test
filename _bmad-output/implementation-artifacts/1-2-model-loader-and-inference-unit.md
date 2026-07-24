---
baseline_commit: 2745842860c31a61c8875b3480dacbde16c6e724
---

# Story 1.2: Model Loader & Inference Unit

Status: done

## Story

As a developer,
I want a model_loader module that loads SSD-MobileNetV3 and exposes an inference unit,
so that inference can be called through a single interface regardless of model internals.

## Acceptance Criteria

1. **Model loading — pretrained COCO weights**
   - Given the service starts with valid configuration
   - When `model_loader.setup()` is called
   - Then `ssdlite320_mobilenet_v3_large` is loaded with TorchVision pretrained COCO weights
   - And the model is moved to GPU (CUDA) if available, else CPU
   - And a class-name mapping for COCO 80 classes is loaded

2. **Inference unit callable interface**
   - Given a list of PIL Images and a confidence threshold
   - When the inference unit is called via `__call__(images: list[PIL.Image], confidence_threshold: float) -> list[list[Detection]]`
   - Then each image is preprocessed (resized to 320x320 with letterboxing/padding, normalized)
   - And inference runs as a batch on GPU
   - And results are postprocessed: bounding boxes mapped back to original image coordinates (normalized [0,1] as [x_min, y_min, x_max, y_max])
   - And detections below the confidence threshold are excluded
   - And a `list[list[Detection]]` is returned where `Detection` has `bbox: list[float]`, `label: str`, `score: float`

3. **Empty input edge case**
   - Given an empty list of images
   - When the inference unit is called
   - Then an empty list is returned without error

## Tasks / Subtasks

- [x] Task 1: Define `Detection` dataclass and `InferenceUnit` protocol (AC: #1, #2)
  - [x] Create `Detection` dataclass with `bbox: list[float]`, `label: str`, `score: float`
  - [x] Create `InferenceUnit` class with `__call__(images: list[PIL.Image.Image], confidence_threshold: float) -> list[list[Detection]]`

- [x] Task 2: Implement preprocessing pipeline (AC: #2)
  - [x] Implement letterbox resize to 320x320 preserving aspect ratio (pad with zero/gray)
  - [x] Apply TorchVision normalization transforms compatible with SSDLite
  - [x] Return both the preprocessed tensor and the scale/offset needed to map boxes back
  - [x] Stack per-image tensors into a batch tensor

- [x] Task 3: Implement postprocessing — coordinate mapping and thresholding (AC: #2)
  - [x] Map raw bbox pixel coords (from 320x320 space) back to original image dims
  - [x] Normalize to [0, 1] range: `[x_min/W, y_min/H, x_max/W, y_max/H]`
  - [x] Filter detections below `confidence_threshold`
  - [x] Map class index to label string using COCO class map

- [x] Task 4: Implement `setup()` — model loading (AC: #1)
  - [x] Load `ssdlite320_mobilenet_v3_large` via `torchvision.models.detection`
  - [x] Use `weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1` (not deprecated `pretrained=True`)
  - [x] Call `model.eval()` after loading
  - [x] Move model to `torch.device("cuda" if torch.cuda.is_available() else "cpu")`
  - [x] Build COCO class-name list from the weights metadata (`.meta["categories"]`)
  - [x] Return `InferenceUnit` instance wrapping model + class map + device

- [x] Task 5: Handle empty batch edge case (AC: #3)
  - [x] If `images == []`, return `[]` immediately before any preprocessing/inference

- [x] Task 6: Write unit tests (AC: #1, #2, #3)
  - [x] Test `setup()` returns an `InferenceUnit` callable (mock torch.hub/torchvision load)
  - [x] Test preprocessing produces correct output shape (3, 320, 320)
  - [x] Test letterboxing preserves aspect ratio and pads correctly
  - [x] Test coordinate mapping from 320x320 back to original dims (normalized)
  - [x] Test confidence threshold filtering
  - [x] Test empty input returns empty list
- [x] Test `Detection` dataclass field names and types

### Review Findings

- [x] [Review][Patch] Do not apply ImageNet normalization before SSDLite [src/model_loader.py:57]
- [x] [Review][Patch] Reverse-map boxes using the actual rounded resize scale [src/model_loader.py:46]
- [x] [Review][Patch] Reject zero-sized images before computing the letterbox scale [src/model_loader.py:45]

## Dev Notes

### Architecture Compliance (AD-2)

This story implements **AD-2 — Module Boundary: Model Loader returns Inference Unit**:

- `model_loader.setup()` handles model instantiation; it returns an `InferenceUnit` callable
- The `InferenceUnit.__call__` signature is the ONLY interface `api.py (predict)` will call
- Preprocessing (FR-4) and postprocessing live INSIDE the inference unit — NOT in `api.py`
- Swapping model architecture = swap the loader; LitAPI hooks do not change (AD-7)
- `model_loader.py` MAY import from `config` for device/threshold defaults but must NOT scatter env var reads

**GCS weight loading is NOT part of this story.** Story 2.1 will replace the TorchVision pretrained load with a GCS download path. This story uses pretrained COCO weights only. The module must be structured so the GCS path can be plugged in later (the `setup()` function should accept an optional `gcs_path` parameter, defaulting to `None`, and fall back to pretrained when `None`).

### Technical Stack — Exact Versions (MUST match)

| Dependency | Version |
|---|---|
| Python | 3.11 |
| PyTorch | 2.13.0 |
| TorchVision | 0.28.0 |
| LitServe | 0.2.17 |
| Pillow | already installed via TorchVision |

**Do NOT add new top-level dependencies** — all required libraries (torch, torchvision, Pillow) are already in `pyproject.toml`.

### Detection Dataclass — Exact Contract

Per AD-2 and the architecture spine, `Detection` MUST have exactly these fields:

```python
from dataclasses import dataclass

@dataclass
class Detection:
    bbox: list[float]   # [x_min, y_min, x_max, y_max] normalized [0.0, 1.0]
    label: str          # COCO class name string
    score: float        # confidence score [0.0, 1.0]
```

Bounding boxes are **normalized** (not pixel coordinates), per Consistency Conventions in the architecture spine. Downstream story 1.4 (encode_response) will rely on this exact shape.

### Inference Unit — Exact Interface

```python
class InferenceUnit:
    def __call__(
        self,
        images: list[PIL.Image.Image],
        confidence_threshold: float,
    ) -> list[list[Detection]]:
        ...
```

- Input: list of PIL Images (already decoded by input_resolver in later stories)
- Output: one `list[Detection]` per input image, preserving order
- Empty input → empty output (no exception)

### TorchVision API — Correct Usage for v0.28.0

Use the new weights enum API (not deprecated `pretrained=True`):

```python
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)

weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
model = ssdlite320_mobilenet_v3_large(weights=weights)
model.eval()

# Extract COCO class names from weights metadata
# weights.meta["categories"] is a list of 91 entries (including background at index 0)
# Use index to label: categories[label_index]
```

The model returns a `list[dict]` per image when called with a `list[Tensor]`:
```python
# model input: list of C,H,W float tensors (normalized, NOT batched)
# model output: list of {"boxes": Tensor[N,4], "labels": Tensor[N], "scores": Tensor[N]}
# boxes are in pixel coords of the INPUT tensor (320x320 letterboxed space)
```

**Important:** SSDLite expects a `list[Tensor]` NOT a batched 4D tensor. Pass `[img_tensor_1, img_tensor_2, ...]`.

### Preprocessing — Letterbox Resize + Normalization

The target size is **320×320**. Use letterboxing (pad to square with gray/zero fill) to preserve aspect ratio:

```python
from torchvision import transforms

preprocess = transforms.Compose([
    transforms.Resize((320, 320)),   # or manual letterbox
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
```

For true letterboxing (preserve aspect ratio), implement manually:
1. Compute scale = `min(320/W, 320/H)`
2. Resize image to `(int(W*scale), int(H*scale))`
3. Paste onto 320×320 blank canvas (gray: `(114, 114, 114)`)
4. Record `(pad_left, pad_top, scale)` to reverse-map bbox coords

To map detected boxes back to original image coords (un-letterbox then normalize):
```
x_orig = (x_320 - pad_left) / scale
x_norm = x_orig / W_original
```
Clamp normalized coords to [0.0, 1.0].

### COCO Class Map — 91 vs 80 Classes

TorchVision's COCO weights use 91 indices (0 = background, 1–90 = objects; some indices are unused/reserved). `weights.meta["categories"]` returns the full list. When mapping `label_index → name`, use `categories[label_index]` directly — do NOT subtract 1. Index 0 = `"__background__"` — detections with label 0 should be skipped (they shouldn't appear in practice since the model filters background, but be defensive).

### File Structure

Only `src/model_loader.py` and `tests/unit/test_model_loader.py` are created/modified:

```
src/
  model_loader.py    # IMPLEMENT fully in this story (currently a stub)
tests/
  unit/
    test_model_loader.py   # CREATE — new file
```

Do NOT modify: `src/api.py`, `src/config.py`, `src/input_resolver.py`, `src/log.py`.

### Current State of `src/model_loader.py`

The file currently contains only:
```python
"""Model loader — GCS download, model instantiation, class-name mapping, and inference unit."""

# TODO: Implement in Story 1.2
```

Replace the TODO with the full implementation. Keep the module docstring.

### Config Integration

Import `settings` from `config` for any config values needed. However, this story does NOT need config values at this layer — the `confidence_threshold` is passed in at call time by the caller (api.py). Device selection uses `torch.cuda.is_available()` directly. No env vars are needed in model_loader for this story.

### Testing Standards

- Use `pytest`; file: `tests/unit/test_model_loader.py`
- **Do NOT load the actual model in unit tests** — it requires GPU/network. Mock `ssdlite320_mobilenet_v3_large` and `SSDLite320_MobileNet_V3_Large_Weights`
- Test preprocessing logic with real small PIL Images (e.g., `PIL.Image.new("RGB", (640, 480))`)
- Test postprocessing with synthetic raw model outputs (manually crafted dicts with `boxes`, `labels`, `scores` tensors)
- Use `unittest.mock.patch` or `pytest-mock` (mocker fixture) — pytest-mock is not in stack; use `unittest.mock`
- Naming: functions `test_<behavior>`, e.g. `test_empty_input_returns_empty_list`
- Run with `uv run pytest tests/unit/test_model_loader.py`

### What NOT to Do

- Do NOT implement GCS weight downloading — that is Story 2.1
- Do NOT add new dependencies to `pyproject.toml` (everything needed is already there)
- Do NOT call `setup()` in the module body — it must only be called from LitAPI's `setup()` hook (Story 1.4)
- Do NOT use `os.environ` directly — import from `config` if needed
- Do NOT use `logging` module directly — log module is Story 2.3; for this story no logging is needed
- Do NOT implement request ID handling — that is Story 1.4
- Do NOT write integration tests yet — that is Story 1.4's responsibility

### Previous Story Learnings (from 1-1)

From Story 1.1 implementation notes:
- `Settings` is a frozen dataclass; use `load_settings()` factory in tests (not module-level singleton) to get fresh instances
- `uv run pytest tests/` is the correct test invocation (not plain `pytest`)
- The `src/` flat layout means imports are `from config import settings`, `from model_loader import ...` — NOT `from src.config import ...`
- Test file naming: `test_<module>.py` under `tests/unit/`
- `tests/unit/__init__.py` already exists — no need to create it
- `pyproject.toml` uses `dependency-groups.dev` for dev deps (modern uv convention)

### Project Structure Notes

- Flat `src/` layout — all modules at the same level
- Model download on first `setup()` call will hit TorchVision's pretrained cache (`~/.cache/torch/hub`)
- In CI/test environments without GPU, ensure `model.eval()` and CPU fallback work
- The model weight file for `ssdlite320_mobilenet_v3_large` COCO is ~14 MB (small, suitable for pretrained testing)

### References

- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#AD-2] — Module Loader returns Inference Unit
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#AD-7] — LitAPI hooks own only serialization
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#Consistency Conventions] — bbox normalization, Detection shape
- [Source: planning-artifacts/epics.md#Story 1.2] — Acceptance criteria
- [Source: implementation-artifacts/1-1-project-scaffolding-and-centralized-config.md#Dev Notes] — Stack versions, testing patterns
- [Source: planning-artifacts/architecture/.../reviews/review-tech-verification.md] — Confirmed `ssdlite320_mobilenet_v3_large` model name and TorchVision API

## Dev Agent Record

### Agent Model Used

claude-sonnet-4.6 (github-copilot)

### Debug Log References

### Completion Notes List

- Implemented `Detection` dataclass with exact contract fields (bbox, label, score)
- Implemented `_letterbox()` with gray (114,114,114) padding, returns scale+offsets for reverse-mapping
- Implemented `_postprocess()`: reverse-letterbox coords, normalize to [0,1], clamp, filter by threshold, skip background (index 0)
- Implemented `InferenceUnit.__call__()`: passes `list[Tensor]` to model (not batched 4D), handles empty input
- Implemented `setup()` using `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`, `model.eval()`, CPU/GPU device selection, and `gcs_path=None` stub for Story 2.1
- 22 unit tests, all passing; 36 total (no regressions)

### File List

- `src/model_loader.py` — full implementation (replaced stub)
- `tests/unit/test_model_loader.py` — new file, 22 unit tests

## Change Log

- 2026-07-22: Implemented Story 1.2 — Detection dataclass, letterbox preprocessing, postprocessing with coord reverse-mapping, InferenceUnit callable, setup() with COCO_V1 weights and gcs_path stub. 22 unit tests added; 36/36 passing.
