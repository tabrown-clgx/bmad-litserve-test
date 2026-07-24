"""Structured JSON logging module (AD-6).

All log entries go to stdout as newline-delimited JSON.
Uses json.dumps + print (not stdlib logging) to avoid buffering/level surprises
in container stdout.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone


def _now() -> str:
    """Return current UTC time in ISO 8601 format."""
    return datetime.now(tz=timezone.utc).isoformat()


def log_request(
    request_id: str,
    image_count: int,
    inference_time_ms: float,
    detection_count: int,
) -> None:
    """Emit a structured JSON log entry for a completed request."""
    print(
        json.dumps(
            {
                "timestamp": _now(),
                "request_id": request_id,
                "image_count": image_count,
                "inference_time_ms": round(inference_time_ms, 3),
                "detection_count": detection_count,
            }
        ),
        flush=True,
    )


def log_error(request_id: str, error_type: str, message: str) -> None:
    """Emit a structured JSON log entry for a request error."""
    print(
        json.dumps(
            {
                "timestamp": _now(),
                "request_id": request_id,
                "error_type": error_type,
                "message": message,
            }
        ),
        flush=True,
    )


def log_startup(status: str, message: str | None = None) -> None:
    """Emit a structured JSON log entry for a startup event."""
    entry: dict = {"timestamp": _now(), "status": status}
    if message is not None:
        entry["message"] = message
    print(json.dumps(entry), flush=True)
