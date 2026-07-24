"""Unit tests for src/config.py — centralized configuration module."""

from __future__ import annotations

import pytest

from src.config import Settings, load_settings


class TestDefaults:
    """Settings should apply correct defaults when no env vars are set."""

    def test_defaults_applied(self, monkeypatch):
        # Clear all config env vars to ensure defaults
        for var in (
            "CONFIDENCE_THRESHOLD",
            "URL_FETCH_TIMEOUT",
            "MAX_BATCH_SIZE",
            "MAX_PAYLOAD_SIZE",
            "MAX_IMAGE_RESOLUTION",
            "MODEL_WEIGHTS_GCS_PATH",
        ):
            monkeypatch.delenv(var, raising=False)

        s = load_settings()

        assert s.confidence_threshold == 0.5
        assert s.url_fetch_timeout == 10
        assert s.max_batch_size == 100
        assert s.max_payload_size == 20_971_520
        assert s.max_image_resolution == 4096
        assert s.model_weights_gcs_path is None


class TestOverrides:
    """Settings should parse env vars when set."""

    def test_all_overrides(self, monkeypatch):
        monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.8")
        monkeypatch.setenv("URL_FETCH_TIMEOUT", "30")
        monkeypatch.setenv("MAX_BATCH_SIZE", "50")
        monkeypatch.setenv("MAX_PAYLOAD_SIZE", "10485760")
        monkeypatch.setenv("MAX_IMAGE_RESOLUTION", "2048")
        monkeypatch.setenv("MODEL_WEIGHTS_GCS_PATH", "gs://bucket/weights")

        s = load_settings()

        assert s.confidence_threshold == 0.8
        assert s.url_fetch_timeout == 30
        assert s.max_batch_size == 50
        assert s.max_payload_size == 10_485_760
        assert s.max_image_resolution == 2048
        assert s.model_weights_gcs_path == "gs://bucket/weights"

    def test_confidence_threshold_boundary_zero(self, monkeypatch):
        monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.0")
        s = load_settings()
        assert s.confidence_threshold == 0.0

    def test_confidence_threshold_boundary_one(self, monkeypatch):
        monkeypatch.setenv("CONFIDENCE_THRESHOLD", "1.0")
        s = load_settings()
        assert s.confidence_threshold == 1.0


class TestFailFast:
    """Settings should raise ValueError on invalid input."""

    def test_non_numeric_confidence_threshold(self, monkeypatch):
        monkeypatch.setenv("CONFIDENCE_THRESHOLD", "abc")
        with pytest.raises(ValueError, match="CONFIDENCE_THRESHOLD must be a valid float"):
            load_settings()

    def test_confidence_threshold_too_high(self, monkeypatch):
        monkeypatch.setenv("CONFIDENCE_THRESHOLD", "1.5")
        with pytest.raises(ValueError, match="CONFIDENCE_THRESHOLD must be between 0.0 and 1.0"):
            load_settings()

    def test_confidence_threshold_negative(self, monkeypatch):
        monkeypatch.setenv("CONFIDENCE_THRESHOLD", "-0.1")
        with pytest.raises(ValueError, match="CONFIDENCE_THRESHOLD must be between 0.0 and 1.0"):
            load_settings()

    def test_confidence_threshold_not_a_number(self, monkeypatch):
        monkeypatch.setenv("CONFIDENCE_THRESHOLD", "nan")
        with pytest.raises(ValueError, match="CONFIDENCE_THRESHOLD must be between 0.0 and 1.0"):
            load_settings()

    def test_non_numeric_url_fetch_timeout(self, monkeypatch):
        monkeypatch.setenv("URL_FETCH_TIMEOUT", "fast")
        with pytest.raises(ValueError, match="URL_FETCH_TIMEOUT must be a valid integer"):
            load_settings()

    def test_zero_url_fetch_timeout(self, monkeypatch):
        monkeypatch.setenv("URL_FETCH_TIMEOUT", "0")
        with pytest.raises(ValueError, match="URL_FETCH_TIMEOUT must be > 0"):
            load_settings()

    def test_negative_max_batch_size(self, monkeypatch):
        monkeypatch.setenv("MAX_BATCH_SIZE", "-1")
        with pytest.raises(ValueError, match="MAX_BATCH_SIZE must be > 0"):
            load_settings()

    def test_non_numeric_max_payload_size(self, monkeypatch):
        monkeypatch.setenv("MAX_PAYLOAD_SIZE", "big")
        with pytest.raises(ValueError, match="MAX_PAYLOAD_SIZE must be a valid integer"):
            load_settings()

    def test_zero_max_image_resolution(self, monkeypatch):
        monkeypatch.setenv("MAX_IMAGE_RESOLUTION", "0")
        with pytest.raises(ValueError, match="MAX_IMAGE_RESOLUTION must be > 0"):
            load_settings()


    def test_gcs_weights_dir_default(self, monkeypatch):
        monkeypatch.delenv("GCS_WEIGHTS_DIR", raising=False)
        s = load_settings()
        assert s.gcs_weights_dir == "/tmp/model_weights"

    def test_gcs_weights_dir_override(self, monkeypatch):
        monkeypatch.setenv("GCS_WEIGHTS_DIR", "/mnt/weights")
        s = load_settings()
        assert s.gcs_weights_dir == "/mnt/weights"


class TestImmutability:
    """Settings should be frozen (immutable)."""

    def test_frozen_settings(self, monkeypatch):
        for var in ("CONFIDENCE_THRESHOLD", "URL_FETCH_TIMEOUT", "MAX_BATCH_SIZE",
                     "MAX_PAYLOAD_SIZE", "MAX_IMAGE_RESOLUTION", "MODEL_WEIGHTS_GCS_PATH"):
            monkeypatch.delenv(var, raising=False)

        s = load_settings()
        with pytest.raises(AttributeError):
            s.confidence_threshold = 0.9  # type: ignore[misc]
