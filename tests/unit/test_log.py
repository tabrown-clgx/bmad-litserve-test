"""Unit tests for src.log — structured JSON logging module."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from src import log


class TestLogRequest:
    """Tests for log.log_request."""

    def test_emits_json_with_required_fields(self, capsys):
        log.log_request(
            request_id="req-123",
            image_count=3,
            inference_time_ms=42.1234,
            detection_count=5,
        )
        captured = capsys.readouterr()
        entry = json.loads(captured.out.strip())

        assert entry["request_id"] == "req-123"
        assert entry["image_count"] == 3
        assert entry["inference_time_ms"] == 42.123  # rounded to 3 decimals
        assert entry["detection_count"] == 5
        assert "timestamp" in entry

    def test_timestamp_is_iso8601(self, capsys):
        log.log_request("r", 0, 0.0, 0)
        entry = json.loads(capsys.readouterr().out.strip())
        # ISO 8601 UTC contains '+00:00' or 'Z'
        assert "+00:00" in entry["timestamp"] or entry["timestamp"].endswith("Z")

    def test_zero_values(self, capsys):
        log.log_request("r", 0, 0.0, 0)
        entry = json.loads(capsys.readouterr().out.strip())
        assert entry["image_count"] == 0
        assert entry["inference_time_ms"] == 0.0
        assert entry["detection_count"] == 0


class TestLogError:
    """Tests for log.log_error."""

    def test_emits_json_with_required_fields(self, capsys):
        log.log_error(
            request_id="req-456",
            error_type="fetch_failed",
            message="URL fetch failed",
        )
        entry = json.loads(capsys.readouterr().out.strip())

        assert entry["request_id"] == "req-456"
        assert entry["error_type"] == "fetch_failed"
        assert entry["message"] == "URL fetch failed"
        assert "timestamp" in entry

    def test_no_extra_fields(self, capsys):
        log.log_error("r", "e", "m")
        entry = json.loads(capsys.readouterr().out.strip())
        assert set(entry.keys()) == {"timestamp", "request_id", "error_type", "message"}


class TestLogStartup:
    """Tests for log.log_startup."""

    @pytest.mark.parametrize("status", ["loading", "ready", "failed"])
    def test_emits_status_and_timestamp(self, capsys, status):
        log.log_startup(status=status)
        entry = json.loads(capsys.readouterr().out.strip())
        assert entry["status"] == status
        assert "timestamp" in entry

    def test_includes_message_when_provided(self, capsys):
        log.log_startup(status="failed", message="OOM")
        entry = json.loads(capsys.readouterr().out.strip())
        assert entry["message"] == "OOM"

    def test_no_message_key_when_none(self, capsys):
        log.log_startup(status="ready")
        entry = json.loads(capsys.readouterr().out.strip())
        assert "message" not in entry
