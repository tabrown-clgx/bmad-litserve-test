# Adversarial Architecture Review

**Spine:** ARCHITECTURE-SPINE.md (Object Detection Inference API)
**Date:** 2026-07-21
**Verdict:** CONDITIONAL PASS

---

## Method

For each probe, two developers independently implement the named modules obeying every AD literally. The question: can they produce code that passes all stated rules yet fails at integration?

---

## Finding 1 — Image data shape between input_resolver and api.py is unspecified

**Probe:** Can input_resolver and api.py disagree on the image data format passed between them?

**Yes.** AD-1 says input_resolver returns "normalized image data (PIL Images)." AD-3 says decode_request must "mark per-image failures." Nothing specifies the container type that carries both success and failure cases.

- Developer A returns `list[PIL.Image.Image | None]` with `None` for failures, plus a separate `list[dict]` of error entries.
- Developer B returns `list[dict]` where each dict has `{"image": PIL.Image, "error": None}` or `{"image": None, "error": {"error": "msg"}}`.
- Developer C returns a named tuple with `.images` and `.errors` fields.

All three obey every AD. api.py's `encode_response` cannot stitch results back "by original input index" (AD-3) without agreeing on this structure.

**Fix:** Add an AD or tighten AD-1/AD-3 to define the resolved-input container type: e.g., `input_resolver returns list[ResolvedInput]` where `ResolvedInput` is a dataclass with `index: int`, `image: PIL.Image.Image | None`, `error: str | None`.

---

## Finding 2 — Inference unit interface is undefined

**Probe:** Can model_loader and api.py disagree on the inference unit's interface?

**Yes.** AD-2 says model_loader "returns a complete inference unit bundling preprocess -> infer -> postprocess." AD-7 says `predict` "delegates to the inference unit." Neither AD specifies the call signature.

- Developer A builds the unit as a callable: `unit(images: list[PIL.Image.Image]) -> list[list[Detection]]`.
- Developer B builds it as an object with three methods: `unit.preprocess(img)`, `unit.infer(batch)`, `unit.postprocess(raw)` — expecting api.py to orchestrate the pipeline.
- Both comply with AD-2 ("bundling preprocess -> infer -> postprocess") and AD-7 ("delegates to the inference unit").

The confidence threshold is also ambiguous: AD-4 and the capability map say FR-6 lives in "api.py (decode_request) + inference unit," but nothing says whether the threshold is passed to the unit or applied after it returns.

**Fix:** Define the inference unit protocol: a single `__call__(images: list[PIL.Image.Image], confidence_threshold: float) -> list[list[Detection]]` or equivalent. Specify `Detection` shape (matches FR-8's `bbox`, `label`, `score`).

---

## Finding 3 — Per-image error entry shape is not structurally defined

**Probe:** Can the error entry shape differ between input_resolver failures and inference failures?

**Yes.** The convention table says `{"error": "<message>"}` for errors, but this is the top-level HTTP error shape. For batch partial failures, AD-3 says "per-image error entries at original index" and the convention says "Batch partial failures: per-image error entries at original index" — but never defines the per-image error entry schema.

- Developer A emits `{"index": 0, "error": "URL timeout"}` for input failures.
- Developer B emits `{"error": "URL timeout"}` positionally (the index IS the array position).
- For inference failures (e.g., a corrupted image that passes decoding but crashes preprocessing), neither AD-1 nor AD-3 says who produces the error entry or what shape it takes.

**Fix:** Define a single `ImageError` schema (e.g., `{"error": str, "error_type": str}`) used at the array position of the failed image, produced by whichever phase fails. Specify that inference-phase failures use the same shape.

---

## Finding 4 — Request ID propagation mechanism is ambiguous

**Probe:** Can the request ID propagation mechanism be implemented incompatibly?

**Yes.** AD-5 says "Caller supplies request ID in request header or body." This is an OR with no priority.

- Developer A checks `X-Request-ID` header first, falls back to body field `request_id`.
- Developer B checks body field `requestId` first, falls back to header `Request-Id`.
- Both obey AD-5. A caller sending the ID in the header with Developer-B's api.py gets a generated UUID instead.

Additionally, AD-6 says the logging module takes request ID, but nothing says how it's threaded — context var, function parameter, or global. Developer A uses `contextvars.ContextVar`; Developer B passes `request_id` as a parameter to every log call. The logging module's interface is incompatible.

**Fix:** Specify: (1) header name (`X-Request-ID`), (2) body field name (`request_id`), (3) priority order (header > body > generated), (4) threading mechanism (e.g., `contextvars` or explicit parameter).

---

## Summary

| # | Gap | Severity | Modules affected |
|---|-----|----------|-----------------|
| 1 | Resolved-input container type undefined | HIGH | input_resolver, api.py |
| 2 | Inference unit call protocol undefined | HIGH | model_loader, api.py |
| 3 | Per-image error entry schema undefined | MEDIUM | input_resolver, api.py (encode_response) |
| 4 | Request ID source and threading undefined | MEDIUM | api.py, logging |

Findings 1 and 2 are integration-breaking: two competent developers building to the spine will produce code that cannot compose without rework. Findings 3 and 4 produce silent correctness bugs (wrong error shapes, lost request IDs).

**Recommendation:** Tighten AD-1, AD-2, AD-3, and AD-5 with the concrete types and protocols noted above, or add a new AD-8 (Interface Contracts) that defines all cross-module data shapes in one place. After that, this spine is solid.
