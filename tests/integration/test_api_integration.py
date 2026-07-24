"""Integration tests for src.api — end-to-end request flow through ObjectDetectionAPI."""

from __future__ import annotations

import base64
import io
from unittest.mock import MagicMock, patch

import PIL.Image
import pytest
from fastapi.testclient import TestClient
from litserve.utils import HTTPException
from litserve import LitServer
from litserve.server import WorkerSetupStatus

from src.api import ObjectDetectionAPI
from src.model_loader import Detection


def _make_base64_image(width: int = 10, height: int = 10) -> str:
    """Create a small valid base64-encoded PNG image."""
    img = PIL.Image.new("RGB", (width, height), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _create_api_with_mock_model() -> ObjectDetectionAPI:
    """Create ObjectDetectionAPI with mocked model setup."""
    with patch("src.api.settings") as mock_settings:
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        api = ObjectDetectionAPI()

    mock_unit = MagicMock()
    api.inference_unit = mock_unit
    api._device = "cpu"
    return api


class TestEndToEndFlow:
    """Integration tests exercising decode_request -> predict -> encode_response."""

    def test_full_flow_with_base64_image(self):
        """AC #1: End-to-end with a real base64 image."""
        api = _create_api_with_mock_model()
        b64 = _make_base64_image()

        det = Detection(bbox=[0.1, 0.2, 0.3, 0.4], label="person", score=0.85)
        api.inference_unit.return_value = [[det]]

        # decode_request (single request)
        with patch("src.api.settings") as ms:
            ms.max_batch_size = 100
            ms.confidence_threshold = 0.5
            ms.max_payload_size = 20_971_520
            decoded = api.decode_request({"images": [b64], "confidence_threshold": 0.7})

        # predict (batched)
        results = api.predict([decoded])

        # encode_response (unbatched single item)
        response = api.encode_response(results[0])

        assert len(response) == 1
        assert "detections" in response[0]
        assert response[0]["detections"][0]["label"] == "person"
        assert response[0]["detections"][0]["score"] == 0.85
        assert response[0]["detections"][0]["bbox"] == [0.1, 0.2, 0.3, 0.4]

    def test_partial_batch_failure(self):
        """AC #2: Mix of valid and invalid images preserves original indices."""
        api = _create_api_with_mock_model()
        b64_valid = _make_base64_image()
        b64_invalid = "not_valid_base64!!!"

        det = Detection(bbox=[0.5, 0.5, 0.8, 0.8], label="cat", score=0.9)
        api.inference_unit.return_value = [[det]]

        with patch("src.api.settings") as ms:
            ms.max_batch_size = 100
            ms.confidence_threshold = 0.5
            ms.max_payload_size = 20_971_520
            ms.max_payload_size = 20_971_520
            ms.max_image_resolution = 4096
            ms.url_fetch_timeout = 10
            decoded = api.decode_request({
                "images": [b64_valid, b64_invalid],
                "confidence_threshold": 0.5,
            })

        results = api.predict([decoded])
        response = api.encode_response(results[0])

        assert len(response) == 2
        # First image succeeded
        assert "detections" in response[0]
        assert response[0]["detections"][0]["label"] == "cat"
        # Second image failed
        assert response[1]["index"] == 1
        assert response[1]["error_type"] == "invalid_image"
        assert "error" in response[1]

    def test_invalid_confidence_threshold_returns_400(self):
        """AC #3: confidence_threshold outside [0.0, 1.0] returns 400."""
        api = _create_api_with_mock_model()

        with patch("src.api.settings") as ms:
            ms.max_batch_size = 100
            ms.confidence_threshold = 0.5
            ms.max_payload_size = 20_971_520
            with pytest.raises(HTTPException) as exc_info:
                api.decode_request({"images": ["x"], "confidence_threshold": 2.0})
        assert exc_info.value.status_code == 400
        assert "confidence_threshold must be between 0.0 and 1.0" in str(exc_info.value.detail)

    def test_batch_too_large_returns_400(self):
        """AC #5: Batch exceeding max returns 400."""
        api = _create_api_with_mock_model()

        with patch("src.api.settings") as ms:
            ms.max_batch_size = 2
            ms.confidence_threshold = 0.5
            ms.max_payload_size = 20_971_520
            with pytest.raises(HTTPException) as exc_info:
                api.decode_request({"images": ["a", "b", "c"]})
        assert exc_info.value.status_code == 400
        assert "batch size exceeds maximum" in str(exc_info.value.detail)


# ---------------------------------------------------------------------------
# /health endpoint integration tests (Story 2.2 — AC: #1, #2, #3)
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """Integration tests for LitServe's /health endpoint (AC: #1, #2, #3)."""

    @staticmethod
    def _server(worker_status: WorkerSetupStatus) -> LitServer:
        with patch("src.api.settings") as mock_settings:
            mock_settings.max_batch_size = 100
            server = LitServer(ObjectDetectionAPI(), accelerator="cpu")
        server.workers_setup_status = {"worker": worker_status}
        return server

    def test_health_returns_200_after_model_loads(self):
        """AC #1: GET /health returns 200 after the worker is ready."""
        response = TestClient(self._server(WorkerSetupStatus.READY).app).get("/health")
        assert response.status_code == 200

    def test_health_returns_503_when_health_is_false(self):
        """AC #2, #3: GET /health returns 503 until a worker is ready."""
        response = TestClient(self._server(WorkerSetupStatus.ERROR).app).get("/health")
        assert response.status_code == 503
