"""LitAPI subclass — lifecycle hooks for the inference service."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict
import json

import litserve as ls
from litserve.utils import HTTPException

from src import log
from src.config import settings
from src.input_resolver import resolve_inputs, ImageResult, ErrorResult
from src.model_loader import setup as model_setup, InferenceUnit


class ObjectDetectionAPI(ls.LitAPI):
    """LitServe API for object detection inference (AD-7)."""

    def __init__(self) -> None:
        super().__init__(
            max_batch_size=settings.max_batch_size,
        )
    def setup(self, device: str) -> None:
        """Load model and store inference unit (AC: #1)."""
        log.log_startup(status="loading")
        try:
            self.inference_unit: InferenceUnit = model_setup(device)
            self._device = device
            log.log_startup(status="ready")
        except Exception as exc:
            log.log_startup(status="failed", message=str(exc))
            raise

    def health(self) -> bool:
        """Defer readiness to LitServe's cross-process worker status."""
        return True

    def decode_request(self, request: dict, **kwargs) -> dict:
        """Parse and validate incoming JSON request (AC: #1, #3, #4, #5, #7).

        In LitServe 0.2.17, `request` is already the parsed JSON body (a dict).
        Headers are not accessible here; request_id comes from body only.
        """
        # Extract request_id (AD-5): body field, then UUID v4 fallback.
        # This must happen before validation so rejected requests remain traceable.
        request_id = request.get("request_id") or str(uuid.uuid4())

        try:
            # Validate images field exists
            images = request.get("images")
            if images is None:
                raise HTTPException(status_code=400, detail="missing 'images' field")
            if not isinstance(images, list) or not all(isinstance(image, str) for image in images):
                raise HTTPException(status_code=400, detail="images must be a list of strings")

            if len(json.dumps(request).encode("utf-8")) > settings.max_payload_size:
                raise HTTPException(status_code=400, detail="payload exceeds maximum size")

            # Validate confidence_threshold
            confidence_threshold = request.get("confidence_threshold", settings.confidence_threshold)
            try:
                confidence_threshold = float(confidence_threshold)
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400,
                    detail="confidence_threshold must be between 0.0 and 1.0",
                )
            if not (0.0 <= confidence_threshold <= 1.0):
                raise HTTPException(
                    status_code=400,
                    detail="confidence_threshold must be between 0.0 and 1.0",
                )

            # Validate batch size (AC: #5)
            if len(images) > settings.max_batch_size:
                raise HTTPException(
                    status_code=400,
                    detail=f"batch size exceeds maximum of {settings.max_batch_size} images",
                )
        except HTTPException as exc:
            log.log_error(request_id, type(exc).__name__, str(exc.detail))
            raise

        # Delegate to input_resolver (AD-1)
        resolved = resolve_inputs(images)

        return {
            "resolved": resolved,
            "confidence_threshold": confidence_threshold,
            "request_id": request_id,
        }

    def predict(self, decoded_batch: list[dict], **kwargs) -> list[list[dict]]:
        """Run inference on batched decoded requests (AC: #1, #2).

        LitServe calls predict with a list of decode_request outputs when
        max_batch_size > 1.
        """
        all_results: list[list[dict]] = []

        for decoded in decoded_batch:
            resolved = decoded["resolved"]
            confidence_threshold = decoded["confidence_threshold"]

            # Separate successful and failed inputs (AD-3 Phase 2)
            valid_images = []
            valid_indices = []
            error_entries: dict[int, dict] = {}

            for item in resolved:
                if isinstance(item, ImageResult):
                    valid_images.append(item.image)
                    valid_indices.append(item.index)
                elif isinstance(item, ErrorResult):
                    error_entries[item.index] = {
                        "index": item.index,
                        "error_type": item.error_type,
                        "error": item.message,
                    }

            # Run inference on valid images only
            if valid_images:
                t0 = time.perf_counter()
                try:
                    detections_list = self.inference_unit(valid_images, confidence_threshold)
                except Exception as exc:
                    log.log_error(decoded["request_id"], type(exc).__name__, str(exc))
                    raise
                inference_time_ms = (time.perf_counter() - t0) * 1000
            else:
                detections_list = []
                inference_time_ms = 0.0

            # Build ordered result list by original index
            result_map: dict[int, dict] = {}
            for idx, detections in zip(valid_indices, detections_list):
                result_map[idx] = {
                    "detections": [asdict(d) for d in detections],
                }

            result_map.update(error_entries)

            total = len(resolved)
            ordered = [result_map[i] for i in range(total)]

            # Log request completion (AC: #1)
            detection_count = sum(
                len(result_map[i].get("detections", []))
                for i in valid_indices
            )
            log.log_request(
                request_id=decoded["request_id"],
                image_count=len(resolved),
                inference_time_ms=inference_time_ms,
                detection_count=detection_count,
            )

            # Log errors (AC: #2)
            for err in error_entries.values():
                log.log_error(
                    request_id=decoded["request_id"],
                    error_type=err["error_type"],
                    message=err["error"],
                )

            all_results.append(ordered)

        return all_results

    def encode_response(self, output: list[dict], **kwargs) -> list[dict]:
        """Convert single request results to JSON-serializable format (AC: #1, #2).

        LitServe calls encode_response once per unbatched item.
        Output is already in the correct format from predict.
        """
        return output


if __name__ == "__main__":
    # Workaround: litserve 0.2.17 crashes if mcp package is present but
    # MCPServer import fails internally. Disable MCP detection.
    import sys as _sys
    if "mcp" not in _sys.modules:
        _sys.modules["mcp"] = None  # type: ignore[assignment]

    api = ObjectDetectionAPI()
    server = ls.LitServer(api)
    server.run(port=8080)
