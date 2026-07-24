---
baseline_commit: NO_VCS
---

# Story 1.1: Project Scaffolding & Centralized Config

Status: done

## Story

As a developer,
I want the project structure and centralized configuration module in place,
so that all subsequent modules have a validated foundation to build on.

## Acceptance Criteria

1. **Project initialized with uv + pyproject.toml**
   - Given the project is initialized with uv + pyproject.toml
   - When dependencies are installed (PyTorch 2.13.0, TorchVision 0.28.0, LitServe 0.2.17, pytest)
   - Then the project builds without errors
   - And the directory structure matches: `src/api.py`, `src/config.py`, `src/input_resolver.py`, `src/model_loader.py`, `src/log.py`, `tests/unit/`, `tests/integration/`

2. **Config module parses environment variables with defaults**
   - Given environment variables are set (CONFIDENCE_THRESHOLD, URL_FETCH_TIMEOUT, MAX_BATCH_SIZE, MAX_PAYLOAD_SIZE, MAX_IMAGE_RESOLUTION)
   - When the config module loads
   - Then all values are parsed to typed Python values with defaults:
     - `CONFIDENCE_THRESHOLD`: float, default `0.5`
     - `URL_FETCH_TIMEOUT`: int (seconds), default `10`
     - `MAX_BATCH_SIZE`: int, default `100`
     - `MAX_PAYLOAD_SIZE`: int (bytes), default `20971520` (20 MB)
     - `MAX_IMAGE_RESOLUTION`: int, default `4096` (meaning 4096x4096)

3. **Config fails fast on invalid values**
   - Given a required environment variable is missing or invalid (e.g., non-numeric CONFIDENCE_THRESHOLD, threshold outside [0.0, 1.0])
   - When the config module loads
   - Then the application raises an exception with a clear error message describing what is missing/invalid

4. **Single source of config truth**
   - Given the config module is loaded
   - When any other module needs configuration
   - Then it imports from `config` — no direct `os.environ` access elsewhere in `src/`

## Tasks / Subtasks

- [x] Task 1: Initialize project with uv (AC: #1)
  - [x] Run `uv init` to create `pyproject.toml`
  - [x] Add dependencies: `torch==2.13.0`, `torchvision==0.28.0`, `litserve==0.2.17`
  - [x] Add dev dependencies: `pytest`
  - [x] Configure `pyproject.toml` metadata (name: `bmad-serve-test`, python: `>=3.11`)
  - [x] Run `uv sync` to verify resolution

- [x] Task 2: Create directory structure (AC: #1)
  - [x] Create `src/` with `__init__.py`
  - [x] Create stub files: `src/api.py`, `src/config.py`, `src/input_resolver.py`, `src/model_loader.py`, `src/log.py`
  - [x] Create `tests/unit/` and `tests/integration/` with `__init__.py`
  - [x] Create `tests/conftest.py`

- [x] Task 3: Implement `src/config.py` (AC: #2, #3, #4)
  - [x] Define a `Settings` dataclass or class with typed fields and defaults
  - [x] Read from `os.environ` with validation
  - [x] Include `MODEL_WEIGHTS_GCS_PATH` (str, no default — optional in this story, required by Story 2.1)
  - [x] Fail fast: raise `ValueError` with descriptive message on invalid config
  - [x] Export a module-level singleton (e.g., `settings = Settings()`) loaded at import time
  - [x] Validate ranges: CONFIDENCE_THRESHOLD in [0.0, 1.0], numeric fields > 0

- [x] Task 4: Write unit tests for config module (AC: #2, #3)
  - [x] Test defaults applied when env vars not set
  - [x] Test overrides when env vars are set
  - [x] Test fail-fast on invalid values (non-numeric, out-of-range)
  - [x] Test fail-fast on missing required vars (when applicable)
  - [x] Use `monkeypatch` to set/unset env vars

- [x] Task 5: Verify build (AC: #1)
  - [x] Run `uv sync` successfully
  - [x] Run `pytest tests/` — all tests pass

### Review Findings

- [x] [Review][Patch] Reject non-finite confidence thresholds [src/config.py:18]

## Dev Notes

### Architecture Compliance (AD-4)

This story implements **AD-4 — Centralized Config Module**:
- Single `config` module reads ALL environment variables at startup
- Validates and exposes typed values
- All other modules import config — **no direct `os.environ` access elsewhere**
- Fails fast on missing/invalid required config

### Technical Stack — Exact Versions

| Dependency | Version | Notes |
|---|---|---|
| Python | 3.11 | Match base image `nvcr.io/nvidia/pytorch:26.06-py3` |
| PyTorch | 2.13.0 | GPU inference (CUDA) |
| TorchVision | 0.28.0 | `ssdlite320_mobilenet_v3_large` pretrained weights |
| LitServe | 0.2.17 | API framework with dynamic batching |
| pytest | latest | Test framework |

### Config Variables — Complete Reference

| Env Var | Type | Default | Validation | Used By |
|---|---|---|---|---|
| `CONFIDENCE_THRESHOLD` | float | 0.5 | [0.0, 1.0] | api.py (decode_request), model_loader |
| `URL_FETCH_TIMEOUT` | int | 10 | > 0 | input_resolver |
| `MAX_BATCH_SIZE` | int | 100 | > 0 | api.py (LitServe config) |
| `MAX_PAYLOAD_SIZE` | int | 20971520 | > 0 | api.py (decode_request) |
| `MAX_IMAGE_RESOLUTION` | int | 4096 | > 0 | input_resolver |
| `MODEL_WEIGHTS_GCS_PATH` | str | None | optional for now | model_loader (Story 2.1) |

### File Structure

All files go under project root (`bmad-serve-test/`):

```
src/
  __init__.py
  api.py            # Stub — LitAPI subclass (Story 1.4)
  config.py          # IMPLEMENT fully in this story
  input_resolver.py  # Stub (Story 1.3)
  model_loader.py    # Stub (Story 1.2)
  log.py             # Stub (Story 2.3)
tests/
  __init__.py
  conftest.py
  unit/
    __init__.py
    test_config.py   # IMPLEMENT fully in this story
  integration/
    __init__.py
pyproject.toml       # IMPLEMENT fully in this story
```

Stub files should contain a module docstring describing their purpose and a `# TODO: Implement in Story X.Y` comment. This prevents import errors in later stories.

### Dependency Management

- Use `uv` (not pip) for all dependency management
- `pyproject.toml` is the single source of truth for dependencies
- Do NOT create `requirements.txt` — uv uses `uv.lock`
- Pin exact versions for PyTorch, TorchVision, LitServe
- Use `[project.optional-dependencies]` or `[tool.uv.dev-dependencies]` for pytest

### Testing Standards

- pytest is the test framework
- Use `monkeypatch.setenv` / `monkeypatch.delenv` for env var tests — do NOT modify `os.environ` directly
- Config singleton must be re-instantiated per test (don't rely on module-level import caching in tests)
- Naming: `test_config.py`, functions `test_<behavior>`

### What NOT to Do

- Do NOT implement inference, input resolution, logging, or API logic — those are Stories 1.2–2.3
- Do NOT add `google-cloud-storage` dependency yet — that's Story 2.1
- Do NOT create a Dockerfile — that's Story 3.1
- Do NOT use `pydantic` for config unless it's already in the stack (it's not) — use stdlib dataclasses or a plain class
- Do NOT add `httpx` or `aiohttp` yet — that's Story 1.3
- Do NOT scatter `os.environ.get()` calls — centralize everything in `config.py`

### Project Structure Notes

- This is a greenfield project — no existing code
- The `src/` directory is a flat module layout (not a package with nested subpackages)
- No `src/__main__.py` needed yet — LitServe entry point comes in Story 1.4
- All source under `src/`, all tests under `tests/`

### References

- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#AD-4] — Centralized Config Module rule
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#Stack] — Exact version pinning
- [Source: planning-artifacts/architecture/.../ARCHITECTURE-SPINE.md#Structural Seed] — Directory layout
- [Source: planning-artifacts/epics.md#Story 1.1] — Acceptance criteria and user story
- [Source: planning-artifacts/prds/.../prd.md#Additional Requirements] — Config defaults and project structure

## Dev Agent Record

### Agent Model Used

claude-opus-4.6 (github-copilot)

### Debug Log References

### Completion Notes List

- pyproject.toml created with pinned dependencies (torch 2.13.0, torchvision 0.28.0, litserve 0.2.17) and pytest as dev dependency
- Used `dependency-groups.dev` (modern uv convention) instead of deprecated `tool.uv.dev-dependencies`
- Configured hatchling build backend with `packages = ["src"]` for flat src layout
- `src/config.py`: frozen dataclass `Settings` with `load_settings()` factory for test re-instantiation
- All env var parsing centralized with `_parse_float` / `_parse_int` helpers; validation in `__post_init__`
- MODULE_WEIGHTS_GCS_PATH is optional (None default) — will become required in Story 2.1
- 13 unit tests covering defaults, overrides, boundary values, fail-fast on invalid input, and immutability
- All 13 tests pass; `uv sync` resolves cleanly

### Change Log

- 2026-07-22: Initial implementation — project scaffolding, config module, unit tests

### File List

- pyproject.toml (new)
- uv.lock (new, auto-generated)
- src/__init__.py (new)
- src/api.py (new, stub)
- src/config.py (new, implemented)
- src/input_resolver.py (new, stub)
- src/model_loader.py (new, stub)
- src/log.py (new, stub)
- tests/__init__.py (new)
- tests/conftest.py (new)
- tests/unit/__init__.py (new)
- tests/unit/test_config.py (new, implemented)
- tests/integration/__init__.py (new)
