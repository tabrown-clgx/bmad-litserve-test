"""Tests for deploy/load_test.py utility functions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Add deploy/ to path so we can import load_test
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deploy"))
import load_test


class TestBuildPredictUrl:
    def test_numeric_endpoint_id(self):
        url = load_test.build_predict_url("my-project", "us-central1", "12345")
        assert url == "https://us-central1-aiplatform.googleapis.com/v1/projects/my-project/locations/us-central1/endpoints/12345:predict"

    def test_full_resource_name(self):
        resource = "projects/my-project/locations/us-central1/endpoints/12345"
        url = load_test.build_predict_url("my-project", "us-central1", resource)
        assert url == f"https://us-central1-aiplatform.googleapis.com/v1/{resource}:predict"

    def test_different_region(self):
        url = load_test.build_predict_url("proj", "europe-west4", "99")
        assert "europe-west4-aiplatform" in url


class TestBuildPayload:
    def test_payload_is_valid_json(self):
        payload = load_test.build_payload()
        data = json.loads(payload)
        assert "instances" in data
        assert len(data["instances"]) == 1
        assert "images" in data["instances"][0]
        assert len(data["instances"][0]["images"]) == 1

    def test_payload_image_is_base64(self):
        payload = load_test.build_payload()
        data = json.loads(payload)
        img = data["instances"][0]["images"][0]
        # Should be valid base64 (no exception)
        import base64
        base64.b64decode(img)


class TestAnalyzeResults:
    def test_all_successful(self):
        results = [{"status": 200, "latency": 0.1 + i * 0.01} for i in range(100)]
        report = load_test.analyze_results(results, rps=50, duration=2)
        assert report["successful"] == 100
        assert report["failed"] == 0
        assert report["throughput_rps"] == 50.0
        assert report["nfr1_met"] is True
        assert report["nfr2_met"] is True

    def test_all_failed(self):
        results = [{"status": 500, "latency": 1.0} for _ in range(50)]
        report = load_test.analyze_results(results, rps=50, duration=1)
        assert report["successful"] == 0
        assert report["failed"] == 50
        assert report["nfr1_met"] is False
        assert report["nfr2_met"] is False

    def test_p99_above_threshold_fails_nfr2(self):
        # 99 fast requests + 1 slow (>5s)
        results = [{"status": 200, "latency": 0.1} for _ in range(99)]
        results.append({"status": 200, "latency": 6.0})
        report = load_test.analyze_results(results, rps=50, duration=2)
        assert report["nfr2_met"] is False

    def test_low_throughput_fails_nfr1(self):
        # Only 10 successful in 1 second when target is 50
        results = [{"status": 200, "latency": 0.1} for _ in range(10)]
        report = load_test.analyze_results(results, rps=50, duration=1)
        assert report["throughput_rps"] == 10.0
        assert report["nfr1_met"] is False

    def test_empty_results(self):
        results: list[dict] = []
        report = load_test.analyze_results(results, rps=50, duration=1)
        assert report["total_requests"] == 0

    def test_errors_list_capped(self):
        results = [{"status": 503, "latency": 0.5, "error": f"err-{i}"} for i in range(20)]
        report = load_test.analyze_results(results, rps=50, duration=1)
        assert len(report["errors"]) <= 10
