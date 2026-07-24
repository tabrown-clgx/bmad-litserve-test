"""Centralized configuration module (AD-4).

All environment variables are read, validated, and exposed here.
No other module should access os.environ directly.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import isfinite


def _parse_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a valid float, got: {raw!r}") from exc


def _parse_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a valid integer, got: {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Application settings parsed from environment variables."""

    confidence_threshold: float = field(default_factory=lambda: _parse_float("CONFIDENCE_THRESHOLD", 0.5))
    url_fetch_timeout: int = field(default_factory=lambda: _parse_int("URL_FETCH_TIMEOUT", 10))
    max_batch_size: int = field(default_factory=lambda: _parse_int("MAX_BATCH_SIZE", 100))
    max_payload_size: int = field(default_factory=lambda: _parse_int("MAX_PAYLOAD_SIZE", 20_971_520))
    max_image_resolution: int = field(default_factory=lambda: _parse_int("MAX_IMAGE_RESOLUTION", 4096))
    model_weights_gcs_path: str | None = field(
        default_factory=lambda: os.environ.get("MODEL_WEIGHTS_GCS_PATH")
    )
    gcs_weights_dir: str = field(
        default_factory=lambda: os.environ.get("GCS_WEIGHTS_DIR", "/tmp/model_weights")
    )

    def __post_init__(self) -> None:
        """Validate settings after initialization."""
        if not isfinite(self.confidence_threshold) or not (0.0 <= self.confidence_threshold <= 1.0):
            raise ValueError(
                f"CONFIDENCE_THRESHOLD must be between 0.0 and 1.0, got: {self.confidence_threshold}"
            )
        if self.url_fetch_timeout <= 0:
            raise ValueError(
                f"URL_FETCH_TIMEOUT must be > 0, got: {self.url_fetch_timeout}"
            )
        if self.max_batch_size <= 0:
            raise ValueError(
                f"MAX_BATCH_SIZE must be > 0, got: {self.max_batch_size}"
            )
        if self.max_payload_size <= 0:
            raise ValueError(
                f"MAX_PAYLOAD_SIZE must be > 0, got: {self.max_payload_size}"
            )
        if self.max_image_resolution <= 0:
            raise ValueError(
                f"MAX_IMAGE_RESOLUTION must be > 0, got: {self.max_image_resolution}"
            )
        if self.model_weights_gcs_path is not None and not self.model_weights_gcs_path.startswith("gs://"):
            raise ValueError(
                f"MODEL_WEIGHTS_GCS_PATH must be a valid gs:// URI, got: {self.model_weights_gcs_path!r}"
            )


def load_settings() -> Settings:
    """Create and return a validated Settings instance.

    Use this factory function in tests to get a fresh instance
    rather than relying on the module-level singleton.
    """
    return Settings()


settings: Settings = load_settings()
