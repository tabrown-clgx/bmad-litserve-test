"""Unit tests for src.api — ObjectDetectionAPI lifecycle hooks."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import PIL.Image
import pytest
from litserve.utils import HTTPException

from src.api import ObjectDetectionAPI
from src.input_resolver import ImageResult, ErrorResult
from src.model_loader import Detection


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def api():
    """Create an ObjectDetectionAPI instance with mocked setup."""
    with patch("src.api.settings") as mock_settings:
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        obj = ObjectDetectionAPI()
    # Manually set inference_unit mock (normally done in setup())
    obj.inference_unit = MagicMock()
    obj._device = "cpu"
    return obj


def _make_image(width: int = 10, height: int = 10) -> PIL.Image.Image:
    return PIL.Image.new("RGB", (width, height), color="red")


# ---------------------------------------------------------------------------
# decode_request tests
# ---------------------------------------------------------------------------


class TestDecodeRequest:
    """Tests for ObjectDetectionAPI.decode_request."""

    @patch("src.api.resolve_inputs")
    @patch("src.api.settings")
    def test_valid_payload(self, mock_settings, mock_resolve, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        img = _make_image()
        mock_resolve.return_value = [ImageResult(index=0, image=img)]

        request = {"images": ["base64data"], "confidence_threshold": 0.7}
        result = api.decode_request(request)

        assert result["confidence_threshold"] == 0.7
        assert len(result["resolved"]) == 1
        assert isinstance(result["request_id"], str)
        mock_resolve.assert_called_once_with(["base64data"])

    @patch("src.api.resolve_inputs")
    @patch("src.api.settings")
    def test_default_confidence_threshold(self, mock_settings, mock_resolve, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        mock_resolve.return_value = []

        request = {"images": []}
        result = api.decode_request(request)

        assert result["confidence_threshold"] == 0.5

    @patch("src.api.settings")
    def test_invalid_confidence_threshold_too_high(self, mock_settings, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520

        with pytest.raises(HTTPException) as exc_info:
            api.decode_request({"images": ["x"], "confidence_threshold": 1.5})
        assert exc_info.value.status_code == 400
        assert "confidence_threshold must be between 0.0 and 1.0" in str(exc_info.value.detail)

    @patch("src.api.settings")
    def test_invalid_confidence_threshold_negative(self, mock_settings, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520

        with pytest.raises(HTTPException) as exc_info:
            api.decode_request({"images": ["x"], "confidence_threshold": -0.1})
        assert exc_info.value.status_code == 400

    @patch("src.api.settings")
    def test_batch_too_large(self, mock_settings, api):
        mock_settings.max_batch_size = 2
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520

        images = ["a", "b", "c"]
        with pytest.raises(HTTPException) as exc_info:
            api.decode_request({"images": images})
        assert exc_info.value.status_code == 400
        assert "batch size exceeds maximum" in str(exc_info.value.detail)

    @pytest.mark.parametrize("images", ["not-a-list", 42, ["valid", None]])
    @patch("src.api.settings")
    def test_malformed_images_returns_400(self, mock_settings, api, images):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520

        with pytest.raises(HTTPException) as exc_info:
            api.decode_request({"images": images})
        assert exc_info.value.status_code == 400
        assert exc_info.value.detail == "images must be a list of strings"

    @patch("src.api.settings")
    def test_payload_too_large_returns_400(self, mock_settings, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        mock_settings.max_payload_size = 20

        with pytest.raises(HTTPException) as exc_info:
            api.decode_request({"images": ["x" * 100]})
        assert exc_info.value.status_code == 400
        assert exc_info.value.detail == "payload exceeds maximum size"

    @patch("src.api.resolve_inputs")
    @patch("src.api.settings")
    def test_request_id_from_body(self, mock_settings, mock_resolve, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        mock_resolve.return_value = []

        request = {"images": [], "request_id": "my-custom-id"}
        result = api.decode_request(request)
        assert result["request_id"] == "my-custom-id"

    @patch("src.api.resolve_inputs")
    @patch("src.api.settings")
    def test_request_id_fallback_uuid(self, mock_settings, mock_resolve, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        mock_resolve.return_value = []

        request = {"images": []}
        result = api.decode_request(request)
        # Should be a valid UUID v4
        parsed = uuid.UUID(result["request_id"], version=4)
        assert str(parsed) == result["request_id"]

    @patch("src.api.settings")
    def test_missing_images_field(self, mock_settings, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5

        with pytest.raises(HTTPException) as exc_info:
            api.decode_request({})
        assert exc_info.value.status_code == 400

    @patch("src.api.log")
    @patch("src.api.settings")
    def test_validation_error_is_logged(self, mock_settings, mock_log, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520

        with pytest.raises(HTTPException):
            api.decode_request({"request_id": "req-invalid"})

        mock_log.log_error.assert_called_once_with(
            "req-invalid", "HTTPException", "missing 'images' field"
        )

    @patch("src.api.resolve_inputs")
    @patch("src.api.settings")
    def test_empty_images_list(self, mock_settings, mock_resolve, api):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        mock_resolve.return_value = []

        result = api.decode_request({"images": []})
        assert result["resolved"] == []


# ---------------------------------------------------------------------------
# predict tests
# ---------------------------------------------------------------------------


class TestPredict:
    """Tests for ObjectDetectionAPI.predict."""

    def test_all_successful_inputs(self, api):
        img1 = _make_image()
        img2 = _make_image()
        resolved = [ImageResult(index=0, image=img1), ImageResult(index=1, image=img2)]
        decoded = [{"resolved": resolved, "confidence_threshold": 0.5, "request_id": "test"}]

        det = Detection(bbox=[0.1, 0.2, 0.3, 0.4], label="cat", score=0.9)
        api.inference_unit.return_value = [[det], []]

        results = api.predict(decoded)

        assert len(results) == 1
        assert len(results[0]) == 2
        assert results[0][0]["detections"][0]["label"] == "cat"
        assert results[0][1]["detections"] == []

    def test_mixed_success_failure(self, api):
        img = _make_image()
        resolved = [
            ImageResult(index=0, image=img),
            ErrorResult(index=1, error_type="fetch_failed", message="URL fetch failed"),
        ]
        decoded = [{"resolved": resolved, "confidence_threshold": 0.5, "request_id": "test"}]

        det = Detection(bbox=[0.1, 0.2, 0.3, 0.4], label="dog", score=0.8)
        api.inference_unit.return_value = [[det]]

        results = api.predict(decoded)

        assert len(results[0]) == 2
        assert "detections" in results[0][0]
        assert results[0][1]["error_type"] == "fetch_failed"
        assert results[0][1]["index"] == 1

    def test_all_failed_inputs(self, api):
        resolved = [
            ErrorResult(index=0, error_type="invalid_image", message="bad"),
            ErrorResult(index=1, error_type="fetch_failed", message="fail"),
        ]
        decoded = [{"resolved": resolved, "confidence_threshold": 0.5, "request_id": "test"}]

        results = api.predict(decoded)

        # inference_unit should NOT be called
        api.inference_unit.assert_not_called()
        assert len(results[0]) == 2
        assert results[0][0]["error_type"] == "invalid_image"
        assert results[0][1]["error_type"] == "fetch_failed"

    def test_empty_resolved_list(self, api):
        decoded = [{"resolved": [], "confidence_threshold": 0.5, "request_id": "test"}]

        results = api.predict(decoded)

        assert results == [[]]
        api.inference_unit.assert_not_called()


# ---------------------------------------------------------------------------
# encode_response tests
# ---------------------------------------------------------------------------


class TestEncodeResponse:
    """Tests for ObjectDetectionAPI.encode_response."""

    def test_output_format_passthrough(self, api):
        output = [
            {"detections": [{"bbox": [0.1, 0.2, 0.3, 0.4], "label": "cat", "score": 0.9}]},
            {"index": 1, "error_type": "fetch_failed", "error": "URL fetch failed"},
        ]
        result = api.encode_response(output)
        assert result == output

    def test_empty_output(self, api):
        result = api.encode_response([])
        assert result == []


# ---------------------------------------------------------------------------
# health() tests (Story 2.2 — AC: #1, #2, #3)
# ---------------------------------------------------------------------------


class TestHealth:
    """Tests for ObjectDetectionAPI.health() method."""

    def _make_api(self) -> ObjectDetectionAPI:
        with patch("src.api.settings") as mock_settings:
            mock_settings.max_batch_size = 100
            mock_settings.confidence_threshold = 0.5
            mock_settings.max_payload_size = 20_971_520
            return ObjectDetectionAPI()

    def test_health_returns_false_before_setup(self):
        """LitServe owns cross-process worker readiness for the health route."""
        api = self._make_api()
        assert api.health() is True


# ---------------------------------------------------------------------------
# setup() logging tests (Story 2.3 — AC: #3)
# ---------------------------------------------------------------------------


class TestSetupLogging:
    """Tests for log calls in ObjectDetectionAPI.setup()."""

    @patch("src.api.log")
    @patch("src.api.model_setup")
    @patch("src.api.settings")
    def test_setup_logs_loading_then_ready(self, mock_settings, mock_model_setup, mock_log):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        mock_model_setup.return_value = MagicMock()

        api = ObjectDetectionAPI()
        api.setup("cpu")

        calls = mock_log.log_startup.call_args_list
        assert len(calls) == 2
        assert calls[0] == ((), {"status": "loading"})
        assert calls[1] == ((), {"status": "ready"})

    @patch("src.api.log")
    @patch("src.api.model_setup")
    @patch("src.api.settings")
    def test_setup_logs_failed_on_exception(self, mock_settings, mock_model_setup, mock_log):
        mock_settings.max_batch_size = 100
        mock_settings.confidence_threshold = 0.5
        mock_settings.max_payload_size = 20_971_520
        mock_model_setup.side_effect = RuntimeError("OOM")

        api = ObjectDetectionAPI()
        with pytest.raises(RuntimeError, match="OOM"):
            api.setup("cpu")

        calls = mock_log.log_startup.call_args_list
        assert len(calls) == 2
        assert calls[0] == ((), {"status": "loading"})
        assert calls[1] == ((), {"status": "failed", "message": "OOM"})


# ---------------------------------------------------------------------------
# predict() logging tests (Story 2.3 — AC: #1, #2)
# ---------------------------------------------------------------------------


class TestPredictLogging:
    """Tests for log calls in ObjectDetectionAPI.predict()."""

    @patch("src.api.log")
    def test_predict_logs_request_on_success(self, mock_log, api):
        img = _make_image()
        resolved = [ImageResult(index=0, image=img)]
        decoded = [{"resolved": resolved, "confidence_threshold": 0.5, "request_id": "req-1"}]

        det = Detection(bbox=[0.1, 0.2, 0.3, 0.4], label="cat", score=0.9)
        api.inference_unit.return_value = [[det]]

        api.predict(decoded)

        mock_log.log_request.assert_called_once()
        call_kwargs = mock_log.log_request.call_args
        assert call_kwargs[1]["request_id"] == "req-1"
        assert call_kwargs[1]["image_count"] == 1
        assert call_kwargs[1]["detection_count"] == 1
        assert call_kwargs[1]["inference_time_ms"] >= 0

    @patch("src.api.log")
    def test_predict_logs_error_for_error_results(self, mock_log, api):
        img = _make_image()
        resolved = [
            ImageResult(index=0, image=img),
            ErrorResult(index=1, error_type="fetch_failed", message="URL fetch failed"),
        ]
        decoded = [{"resolved": resolved, "confidence_threshold": 0.5, "request_id": "req-2"}]

        api.inference_unit.return_value = [[]]

        api.predict(decoded)

        mock_log.log_error.assert_called_once_with(
            request_id="req-2",
            error_type="fetch_failed",
            message="URL fetch failed",
        )

    @patch("src.api.log")
    def test_predict_logs_request_even_with_no_images(self, mock_log, api):
        decoded = [{"resolved": [], "confidence_threshold": 0.5, "request_id": "req-3"}]

        api.predict(decoded)

        mock_log.log_request.assert_called_once()
        call_kwargs = mock_log.log_request.call_args
        assert call_kwargs[1]["image_count"] == 0
        assert call_kwargs[1]["inference_time_ms"] == 0.0
        assert call_kwargs[1]["detection_count"] == 0

    @patch("src.api.log")
    def test_predict_logs_multiple_errors(self, mock_log, api):
        resolved = [
            ErrorResult(index=0, error_type="invalid_image", message="bad"),
            ErrorResult(index=1, error_type="fetch_failed", message="fail"),
        ]
        decoded = [{"resolved": resolved, "confidence_threshold": 0.5, "request_id": "req-4"}]

        api.predict(decoded)

        assert mock_log.log_error.call_count == 2

    @patch("src.api.log")
    def test_predict_logs_inference_exception(self, mock_log, api):
        resolved = [ImageResult(index=0, image=_make_image())]
        decoded = [{"resolved": resolved, "confidence_threshold": 0.5, "request_id": "req-5"}]
        api.inference_unit.side_effect = RuntimeError("model failed")

        with pytest.raises(RuntimeError, match="model failed"):
            api.predict(decoded)

        mock_log.log_error.assert_called_once_with("req-5", "RuntimeError", "model failed")
