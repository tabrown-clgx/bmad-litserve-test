# Tech Verification Review — Architecture Spine

**Reviewer:** Tech Verification Agent
**Date:** 2026-07-21
**Verdict:** CONDITIONAL PASS

---

## Summary

The architecture spine's technology claims were verified against PyPI, GitHub source, NGC Catalog, and PyTorch documentation. Most claims hold. Two findings require attention before implementation; the remaining are informational.

---

## Findings

### F1 — LitServe 0.2.17 is stale (7 months old) — MEDIUM RISK

**Claim:** LitServe 0.2.17
**Reality:** LitServe 0.2.17 exists on PyPI (released Dec 23, 2025) and is currently the latest stable release. However, it is 7 months old. No newer stable release exists, but development has continued (pre-releases may exist). The version is valid but the team should verify no critical fixes have landed on `main` since December 2025 that would warrant building from source or waiting for 0.2.18.

**Action:** Acceptable to pin 0.2.17. Monitor for a newer release before production deployment.

### F2 — LitAPI hooks: CONFIRMED with caveat on `decode_request` signature

**Claim:** LitAPI has `setup`, `decode_request`, `predict`, `encode_response` hooks.
**Reality:** Confirmed from GitHub source (`src/litserve/api.py`). All four methods exist on the `LitAPI` base class:
- `setup(self, device)` — loads model
- `decode_request(self, request, **kwargs)` — converts request payload
- `predict(self, x, **kwargs)` — runs inference
- `encode_response(self, output, **kwargs)` — converts output

The spine's description of these hooks is accurate.

### F3 — LitServe `/health` endpoint: CONFIRMED

**Claim:** LitServe has a built-in `/health` endpoint (FR-12).
**Reality:** Confirmed. The `LitAPI` base class has a `health()` method documented as: "This method is used in the /health endpoint of the server to determine the health status." Users can override it for custom health checks. The spine's reliance on this as a built-in is correct.

### F4 — LitServe "test client": NOT CONFIRMED as a first-class feature — LOW RISK

**Claim:** The structural seed references `integration/` tests using "LitServe test client."
**Reality:** LitServe has a `python_client.py` module, not a dedicated test client. There is no `test_client.py` in the source tree. The repo does have a `test_examples/` directory, but that appears to be example tests, not a test client utility. Integration testing will likely require using `httpx.AsyncClient` or `requests` against a running server, or using FastAPI's `TestClient` (since LitServe is built on FastAPI). This is a minor documentation inaccuracy in the spine — the approach works, but the phrase "LitServe test client" implies a built-in utility that doesn't exist under that name.

**Action:** Update the structural seed comment from "LitServe test client tests" to "integration tests (httpx/TestClient against LitServer)" or verify if `python_client.py` serves this purpose.

### F5 — PyTorch 2.13.0 + TorchVision 0.28.0 compatibility: CONFIRMED

**Claim:** PyTorch 2.13.0 and TorchVision 0.28.0.
**Reality:** Both exist on PyPI, both released Jul 8, 2026. The TorchVision compatibility table shows `torch 2.12 -> torchvision 0.27`, and the pattern `torch 2.13 -> torchvision 0.28` is consistent. These are the latest releases and are compatible. Python 3.11 is supported by both.

### F6 — `nvcr.io/nvidia/pytorch` container and L4 GPU support: CONFIRMED

**Claim:** Base image `nvcr.io/nvidia/pytorch` supports L4 GPUs.
**Reality:** Confirmed on NGC Catalog. The container exists with tags through `26.06-py3`. L4 GPUs (Ada Lovelace, compute capability 8.9) are supported by CUDA 11.8+ which all recent NGC PyTorch containers include. The spine should pin a specific tag (e.g., `26.06-py3`) rather than leaving it as "matching CUDA for L4."

**Action:** Pin a specific NGC container tag in the Dockerfile or stack table.

### F7 — SSD-MobileNetV3 with COCO pretrained weights: CONFIRMED

**Claim:** SSD-MobileNetV3 is available in TorchVision with COCO pretrained weights.
**Reality:** Confirmed from PyTorch docs. `torchvision.models.detection.ssdlite320_mobilenet_v3_large` exists with `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1` weights (box mAP 21.3 on COCO-val2017, 13.4 MB). Note the exact model name is `ssdlite320_mobilenet_v3_large`, not "SSD-MobileNetV3" — the spine should use the precise TorchVision name to avoid ambiguity.

---

## Version Compatibility Matrix (Verified)

| Component | Spine Version | Latest on PyPI | Status |
|-----------|--------------|----------------|--------|
| LitServe | 0.2.17 | 0.2.17 | Current (but 7mo old) |
| PyTorch | 2.13.0 | 2.13.0 | Current |
| TorchVision | 0.28.0 | 0.28.0 | Current |
| Python | 3.11 | supported by all | OK |
| NGC PyTorch | unspecified tag | 26.06-py3 | Pin needed |

---

## Verdict Rationale

**CONDITIONAL PASS** — All core technology claims are verified and versions are real and compatible. Two conditions before proceeding to implementation:

1. Pin the NGC container tag (F6)
2. Clarify the "test client" reference — either confirm `python_client.py` serves this role or update to reflect the actual integration test approach (F4)

Neither condition is blocking for architecture approval, but both should be resolved before the first story is written.
