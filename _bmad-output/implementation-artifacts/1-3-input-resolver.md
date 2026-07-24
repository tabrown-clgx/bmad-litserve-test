---
baseline_commit: 2745842860c31a61c8875b3480dacbde16c6e724
---

# Story 1.3: Input Resolver

Status: done

## Story

As a pipeline service,
I want to submit images as base64 strings or URLs in a single request,
So that I can use whichever input method is convenient without worrying about format.

## Acceptance Criteria

1. **Base64 decoding** — Given valid base64-encoded images (JPEG, PNG, WebP, GIF, BMP, TIFF), `input_resolver` decodes each to a PIL Image and returns `ImageResult(index, image)`.

2. **Base64 error handling** — Given malformed base64 or non-image data, returns `ErrorResult(index, "invalid_image", message)` for that entry.

3. **URL fetching** — Given valid HTTP/HTTPS or GCS signed URLs, fetches each image with `URL_FETCH_TIMEOUT` (default 10s from config) and returns `ImageResult(index, image)`.

4. **URL error handling** — Given an unreachable URL or non-image content, returns `ErrorResult(index, "fetch_failed", message)` for that entry.

5. **Mixed input** — Given a mix of base64 and URL images in one request, all entries are resolved and returned as `list[ResolvedInput]` preserving original index order.

6. **Oversize rejection** — Given an image exceeding 4096x4096 pixels (NFR-3, `settings.max_image_resolution`), returns `ErrorResult(index, "image_too_large", message)`.

## Tasks / Subtasks

- [x] Task 1: Define data types (AC: #1, #2, #4)
  - [x] `ImageResult` dataclass: `index: int`, `image: PIL.Image.Image`
  - [x] `ErrorResult` dataclass: `index: int`, `error_type: str`, `message: str`
  - [x] `ResolvedInput = ImageResult | ErrorResult` type alias
- [x] Task 2: Implement base64 decoding (AC: #1, #2)
  - [x] Detect base64 input (string without `://` scheme)
  - [x] Decode with `base64.b64decode`, open with `PIL.Image.open(io.BytesIO(...))`
  - [x] Convert to RGB mode for consistency with model expectations
  - [x] Catch `binascii.Error`, `PIL.UnidentifiedImageError`, other exceptions -> `ErrorResult`
- [x] Task 3: Implement URL fetching (AC: #3, #4)
  - [x] Detect URL input (string containing `://`)
  - [x] Use `urllib.request.urlopen` with `timeout=settings.url_fetch_timeout` (no new deps)
  - [x] Read response bytes, open with `PIL.Image.open(io.BytesIO(...))`
  - [x] Convert to RGB mode
  - [x] Catch `URLError`, `HTTPError`, timeout, `PIL.UnidentifiedImageError` -> `ErrorResult("fetch_failed", ...)`
- [x] Task 4: Implement resolution check (AC: #6)
  - [x] After successful decode/fetch, check `max(width, height) > settings.max_image_resolution`
  - [x] If oversized -> `ErrorResult(index, "image_too_large", f"Image {width}x{height} exceeds {settings.max_image_resolution}x{settings.max_image_resolution}")`
- [x] Task 5: Implement `resolve_inputs()` orchestrator (AC: #5)
  - [x] Signature: `resolve_inputs(inputs: list[str], settings: Settings | None = None) -> list[ResolvedInput]`
  - [x] Accept optional `Settings` param (default to module-level `settings` singleton) for testability
  - [x] Iterate inputs with `enumerate` to preserve index
  - [x] Classify each as base64 or URL, delegate to appropriate handler
  - [x] Return `list[ResolvedInput]` in original index order
- [x] Task 6: Write unit tests (all ACs)
  - [x] Test valid base64 JPEG, PNG decoding -> `ImageResult`
  - [x] Test malformed base64 -> `ErrorResult("invalid_image", ...)`
  - [x] Test non-image base64 data -> `ErrorResult("invalid_image", ...)`
  - [x] Test valid URL fetch (mock `urllib.request.urlopen`) -> `ImageResult`
  - [x] Test unreachable URL -> `ErrorResult("fetch_failed", ...)`
  - [x] Test URL returning non-image content -> `ErrorResult("fetch_failed", ...)`
  - [x] Test URL timeout -> `ErrorResult("fetch_failed", ...)`
  - [x] Test mixed base64 + URL inputs -> correct order preserved
  - [x] Test oversized image (e.g., 5000x5000) -> `ErrorResult("image_too_large", ...)`
  - [x] Test empty inputs list -> empty list returned
- [x] Test image mode conversion (RGBA, L, P -> RGB)

### Review Findings

- [x] [Review][Decision] Define input-size and URL-network limits — reuse `MAX_PAYLOAD_SIZE` as the compressed-byte limit and permit only public HTTP(S) destinations, including across redirects.
- [x] [Review][Patch] Restrict URL inputs to HTTP and HTTPS [src/input_resolver.py:60]
- [x] [Review][Patch] Check image dimensions before fully decoding pixels [src/input_resolver.py:101]
- [x] [Review][Patch] Do not expose raw fetch or decoder exceptions in client errors [src/input_resolver.py:92]

## Dev Notes

### Architecture Compliance

- **AD-1 (Module Boundary: Input Resolver):** This module is the core of AD-1. It must be independently testable and mockable. `decode_request` in Story 1.4 will delegate to this module and receive `list[ResolvedInput]`.
- **AD-3 (Two-Phase Batch Error Isolation):** `ResolvedInput` is the phase 1 output. Only `ImageResult` entries proceed to GPU inference in phase 2. `ErrorResult` entries are stitched back by `encode_response` (Story 1.4).
- **AD-4 (Centralized Config):** Import `settings` from `config` module. Do NOT access `os.environ` directly. Use `settings.url_fetch_timeout` and `settings.max_image_resolution`.
- **AD-7 (LitAPI Hooks Own Only Serialization):** This module does NOT parse JSON requests or construct HTTP responses. It receives already-extracted input strings and returns typed results.

### Data Type Contract

The `ResolvedInput` union type is critical — Story 1.4's `api.py` will use it:
```python
from dataclasses import dataclass
import PIL.Image

@dataclass
class ImageResult:
    index: int
    image: PIL.Image.Image

@dataclass
class ErrorResult:
    index: int
    error_type: str  # "invalid_image" | "fetch_failed" | "image_too_large"
    message: str

ResolvedInput = ImageResult | ErrorResult
```

### Implementation Details

- **No new dependencies.** Use only stdlib (`base64`, `io`, `urllib.request`, `urllib.error`) + PIL (already installed via torchvision).
- **Input classification heuristic:** If string contains `://` it's a URL; otherwise treat as base64. This is simple and sufficient for the supported protocols (http://, https://, GCS signed URLs which are https://).
- **Image mode conversion:** The model expects RGB. After opening, call `image.convert("RGB")` to handle RGBA, L, P, CMYK inputs. This is consistent with how `model_loader.py` expects `PIL.Image.Image` inputs.
- **Resolution check uses both dimensions:** `width > max_image_resolution or height > max_image_resolution` (NFR-3 says 4096x4096, meaning each dimension independently).
- **Error messages should be descriptive** but not leak internal details (e.g., don't include full stack traces in the message string).

### Testing Patterns (from Story 1.2)

- Use `pytest`; file: `tests/unit/test_input_resolver.py`
- Use `unittest.mock.patch` for mocking (NOT pytest-mock — it's not in the stack)
- Mock `urllib.request.urlopen` for URL tests — do NOT make real HTTP calls
- Create real small PIL Images for base64 tests: save to `io.BytesIO`, base64-encode
- Naming: `test_<behavior>`, e.g. `test_valid_base64_jpeg_returns_image_result`
- Run with `uv run pytest tests/unit/test_input_resolver.py`
- Flat `src/` imports: `from input_resolver import resolve_inputs, ImageResult, ErrorResult`

### What NOT to Do

- Do NOT implement JSON request parsing — that is Story 1.4 (`decode_request`)
- Do NOT implement HTTP response formatting — that is Story 1.4 (`encode_response`)
- Do NOT add new dependencies to `pyproject.toml`
- Do NOT use `os.environ` directly — import from `config`
- Do NOT use `requests` library — it's not in the stack; use `urllib.request`
- Do NOT use `logging` module directly — log module is Story 2.3
- Do NOT use `asyncio` or `aiohttp` — keep it synchronous per architecture
- Do NOT implement request ID handling — that is Story 1.4/2.3
- Do NOT write integration tests — that is Story 1.4's responsibility
- Do NOT strip data-URI prefixes (e.g., `data:image/png;base64,`) — the caller sends raw base64 per FR-1

### Previous Story Learnings (from 1-1 and 1-2)

- `Settings` is a frozen dataclass; use `load_settings()` factory in tests for fresh instances
- `uv run pytest tests/` is the correct test invocation
- Flat `src/` layout: imports are `from config import settings`, `from input_resolver import ...` — NOT `from src.config import ...`
- Test file naming: `test_<module>.py` under `tests/unit/`
- `tests/unit/__init__.py` already exists
- `pyproject.toml` uses `dependency-groups.dev` for dev deps

### Project Structure Notes

- File to implement: `src/input_resolver.py` (stub exists with TODO comment — replace entirely)
- New test file: `tests/unit/test_input_resolver.py`
- No other files should be created or modified
- Current test count: 36 passing (14 config + 22 model_loader). Target: no regressions.

### References

- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#AD-1] — Module Boundary: Input Resolver
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#AD-3] — Two-Phase Batch Error Isolation
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#AD-4] — Centralized Config Module
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#Consistency Conventions] — Error shape, config defaults
- [Source: planning-artifacts/epics.md#Story 1.3] — Acceptance criteria
- [Source: planning-artifacts/epics.md#Story 1.4] — Downstream consumer of ResolvedInput
- [Source: implementation-artifacts/1-2-model-loader-and-inference-unit.md#Dev Notes] — Testing patterns, import conventions
- [Source: src/config.py] — Settings dataclass with url_fetch_timeout, max_image_resolution
- [Source: src/model_loader.py] — InferenceUnit expects list[PIL.Image.Image]

## Dev Agent Record

### Agent Model Used

claude-opus-4.6 (github-copilot)

### Debug Log References

### Completion Notes List

- Implemented `ImageResult`, `ErrorResult` dataclasses and `ResolvedInput` type alias per AD-1/AD-3 contract
- Implemented `_resolve_base64()`: base64 decode with `validate=True`, PIL open with `.load()` to catch truncated data, RGB conversion
- Implemented `_resolve_url()`: `urllib.request.urlopen` with configurable timeout, same PIL open/load/convert pattern
- Implemented `_check_resolution()`: per-dimension check against `settings.max_image_resolution`
- Implemented `resolve_inputs()` orchestrator with `://` heuristic for URL vs base64 classification, optional Settings param for testability
- Note: imports use `from src.config import ...` (not flat `from config import ...`) — matches actual codebase convention from Story 1-2 tests
- 21 unit tests added, all passing; 61 total (no regressions: 14 config + 21 input_resolver + 26 model_loader)
- No new dependencies added

### File List

- `src/input_resolver.py` — full implementation (replaced stub)
- `tests/unit/test_input_resolver.py` — new file, 21 unit tests

## Change Log

- 2026-07-22: Implemented Story 1.3 — ImageResult/ErrorResult data types, base64 decoding, URL fetching, resolution check, resolve_inputs orchestrator. 21 unit tests added; 61/61 passing.
