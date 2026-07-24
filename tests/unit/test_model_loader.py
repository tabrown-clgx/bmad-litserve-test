"""Unit tests for model_loader.py (Story 1.2).

All tests are isolated — the actual SSDLite model is NEVER loaded.
torch/torchvision are mocked where needed; preprocessing/postprocessing
logic is exercised with synthetic data.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import PIL.Image
import pytest
import torch

# ---------------------------------------------------------------------------
# Import the module under test
# ---------------------------------------------------------------------------
from src import model_loader
from src.model_loader import Detection, InferenceUnit, _letterbox, _postprocess, setup, _download_from_gcs, _load_weights_from_local
from torchvision.models.detection import ssdlite320_mobilenet_v3_large


# ===========================================================================
# Detection dataclass
# ===========================================================================

class TestDetectionDataclass:
    def test_field_names_and_types(self):
        d = Detection(bbox=[0.1, 0.2, 0.3, 0.4], label="cat", score=0.9)
        assert isinstance(d.bbox, list)
        assert isinstance(d.label, str)
        assert isinstance(d.score, float)
        assert d.bbox == [0.1, 0.2, 0.3, 0.4]
        assert d.label == "cat"
        assert d.score == 0.9

    def test_equality(self):
        d1 = Detection(bbox=[0.0, 0.0, 1.0, 1.0], label="dog", score=0.5)
        d2 = Detection(bbox=[0.0, 0.0, 1.0, 1.0], label="dog", score=0.5)
        assert d1 == d2


# ===========================================================================
# Preprocessing — _letterbox
# ===========================================================================

class TestLetterbox:
    def test_output_shape_is_3x320x320(self):
        img = PIL.Image.new("RGB", (640, 480))
        tensor, scale_x, scale_y, pad_left, pad_top = _letterbox(img)
        assert tensor.shape == (3, 320, 320)

    def test_landscape_image_pad_top(self):
        """Wide image: should have vertical padding, no horizontal padding."""
        img = PIL.Image.new("RGB", (640, 320))
        tensor, scale_x, scale_y, pad_left, pad_top = _letterbox(img)
        # scale = min(320/640, 320/320) = 0.5
        assert abs(scale_x - 0.5) < 1e-6
        assert abs(scale_y - 0.5) < 1e-6
        assert pad_left == 0
        # new_h = 160 → pad_top = (320 - 160) // 2 = 80
        assert pad_top == 80

    def test_portrait_image_pad_left(self):
        """Tall image: should have horizontal padding, no vertical padding."""
        img = PIL.Image.new("RGB", (320, 640))
        tensor, scale_x, scale_y, pad_left, pad_top = _letterbox(img)
        assert abs(scale_x - 0.5) < 1e-6
        assert abs(scale_y - 0.5) < 1e-6
        assert pad_left == 80
        assert pad_top == 0

    def test_square_image_no_padding(self):
        img = PIL.Image.new("RGB", (400, 400))
        tensor, scale_x, scale_y, pad_left, pad_top = _letterbox(img)
        assert pad_left == 0
        assert pad_top == 0

    def test_aspect_ratio_preserved(self):
        """After letterboxing a 2:1 image, scale and pads are consistent."""
        img = PIL.Image.new("RGB", (640, 320))
        _, scale_x, scale_y, pad_left, pad_top = _letterbox(img)
        new_w = int(640 * scale_x)
        new_h = int(320 * scale_y)
        assert new_w + 2 * pad_left <= 320
        assert new_h + 2 * pad_top <= 320

    def test_tensor_values_remain_in_unit_interval(self):
        tensor, *_ = _letterbox(PIL.Image.new("RGB", (320, 320), "white"))
        assert torch.all(tensor >= 0.0)
        assert torch.all(tensor <= 1.0)

    def test_zero_sized_image_is_rejected(self):
        image = MagicMock()
        image.size = (0, 100)
        with pytest.raises(ValueError, match="dimensions must be positive"):
            _letterbox(image)


# ===========================================================================
# Postprocessing — _postprocess
# ===========================================================================

CATEGORIES = ["__background__"] + [f"class_{i}" for i in range(1, 91)]


def _make_raw(boxes, labels, scores):
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "scores": torch.tensor(scores, dtype=torch.float32),
    }


class TestPostprocess:
    def test_confidence_threshold_filtering(self):
        raw = [_make_raw([[0.0, 0.0, 160.0, 160.0]], [1], [0.3])]
        meta = [(320, 320, 1.0, 1.0, 0, 0)]
        result = _postprocess(raw, meta, confidence_threshold=0.5, categories=CATEGORIES)
        assert result == [[]]

    def test_detection_above_threshold_is_included(self):
        raw = [_make_raw([[0.0, 0.0, 320.0, 320.0]], [1], [0.9])]
        meta = [(320, 320, 1.0, 1.0, 0, 0)]
        result = _postprocess(raw, meta, confidence_threshold=0.5, categories=CATEGORIES)
        assert len(result[0]) == 1
        det = result[0][0]
        assert det.label == "class_1"
        assert abs(det.score - 0.9) < 1e-5

    def test_coordinate_mapping_no_padding(self):
        """Box at full 320x320 should map to [0,0,1,1] when no padding."""
        raw = [_make_raw([[0.0, 0.0, 320.0, 320.0]], [2], [0.8])]
        # orig 320x320, scale=1.0, no padding
        meta = [(320, 320, 1.0, 1.0, 0, 0)]
        result = _postprocess(raw, meta, confidence_threshold=0.5, categories=CATEGORIES)
        bbox = result[0][0].bbox
        assert abs(bbox[0] - 0.0) < 1e-5
        assert abs(bbox[1] - 0.0) < 1e-5
        assert abs(bbox[2] - 1.0) < 1e-5
        assert abs(bbox[3] - 1.0) < 1e-5

    def test_coordinate_mapping_with_padding(self):
        """Verify reverse-letterbox with horizontal padding (portrait original)."""
        # Original 320x640, scale=0.5, pad_left=80, pad_top=0
        # new_w=160, new_h=320 — fits vertically
        # A box that covers the full content area in 320-space:
        #   x: [80, 240], y: [0, 320]
        # Un-padded: x_orig = (80-80)/0.5=0, x_max_orig=(240-80)/0.5=320
        # Normalized: x_min=0/320=0, x_max=320/320=1
        raw = [_make_raw([[80.0, 0.0, 240.0, 320.0]], [3], [0.95])]
        meta = [(320, 640, 0.5, 0.5, 80, 0)]
        result = _postprocess(raw, meta, confidence_threshold=0.5, categories=CATEGORIES)
        bbox = result[0][0].bbox
        assert abs(bbox[0] - 0.0) < 1e-4
        assert abs(bbox[2] - 1.0) < 1e-4

    def test_background_label_skipped(self):
        raw = [_make_raw([[0.0, 0.0, 100.0, 100.0]], [0], [0.99])]
        meta = [(320, 320, 1.0, 1.0, 0, 0)]
        result = _postprocess(raw, meta, confidence_threshold=0.1, categories=CATEGORIES)
        assert result == [[]]

    def test_normalized_coords_clamped_to_0_1(self):
        # Box slightly outside 320x320 space (model can produce these)
        raw = [_make_raw([[-5.0, -5.0, 325.0, 325.0]], [1], [0.8])]
        meta = [(320, 320, 1.0, 1.0, 0, 0)]
        result = _postprocess(raw, meta, confidence_threshold=0.5, categories=CATEGORIES)
        bbox = result[0][0].bbox
        for coord in bbox:
            assert 0.0 <= coord <= 1.0

    def test_multiple_images(self):
        raw = [
            _make_raw([[0.0, 0.0, 320.0, 320.0]], [1], [0.9]),
            _make_raw([[0.0, 0.0, 320.0, 320.0]], [2], [0.8]),
        ]
        meta = [(320, 320, 1.0, 1.0, 0, 0), (320, 320, 1.0, 1.0, 0, 0)]
        result = _postprocess(raw, meta, confidence_threshold=0.5, categories=CATEGORIES)
        assert len(result) == 2
        assert result[0][0].label == "class_1"
        assert result[1][0].label == "class_2"

    def test_coordinate_mapping_uses_realized_resize_scale(self):
        image = PIL.Image.new("RGB", (1000, 333))
        _, scale_x, scale_y, pad_left, pad_top = _letterbox(image)
        raw = [_make_raw([[pad_left, pad_top, pad_left + 320, pad_top + 106]], [1], [0.9])]
        result = _postprocess(
            raw,
            [(1000, 333, scale_x, scale_y, pad_left, pad_top)],
            confidence_threshold=0.5,
            categories=CATEGORIES,
        )
        assert result[0][0].bbox == pytest.approx([0.0, 0.0, 1.0, 1.0])

    def test_negative_label_and_non_finite_score_are_skipped(self):
        raw = [_make_raw([[0.0, 0.0, 320.0, 320.0], [0.0, 0.0, 320.0, 320.0]], [-1, 1], [0.9, float("nan")])]
        result = _postprocess(raw, [(320, 320, 1.0, 1.0, 0, 0)], 0.5, CATEGORIES)
        assert result == [[]]


# ===========================================================================
# InferenceUnit
# ===========================================================================

class TestInferenceUnit:
    def _make_unit(self):
        mock_model = MagicMock()
        # Return one detection per image
        mock_model.return_value = [
            {
                "boxes": torch.tensor([[0.0, 0.0, 320.0, 320.0]]),
                "labels": torch.tensor([1]),
                "scores": torch.tensor([0.9]),
            }
        ]
        categories = CATEGORIES
        device = torch.device("cpu")
        return InferenceUnit(model=mock_model, categories=categories, device=device)

    def test_empty_input_returns_empty_list(self):
        unit = self._make_unit()
        result = unit([], confidence_threshold=0.5)
        assert result == []

    def test_single_image_returns_detections(self):
        unit = self._make_unit()
        img = PIL.Image.new("RGB", (320, 320))
        result = unit([img], confidence_threshold=0.5)
        assert len(result) == 1
        assert len(result[0]) == 1
        assert isinstance(result[0][0], Detection)

    def test_model_called_with_list_of_tensors(self):
        """SSDLite must receive list[Tensor], not a batched 4D tensor."""
        mock_model = MagicMock()
        mock_model.return_value = [
            {"boxes": torch.zeros((0, 4)), "labels": torch.zeros(0, dtype=torch.int64), "scores": torch.zeros(0)}
        ]
        unit = InferenceUnit(model=mock_model, categories=CATEGORIES, device=torch.device("cpu"))
        img = PIL.Image.new("RGB", (320, 320))
        unit([img], confidence_threshold=0.5)
        call_args = mock_model.call_args[0][0]
        assert isinstance(call_args, list)
        assert len(call_args) == 1
        assert call_args[0].shape == (3, 320, 320)

    def test_returns_callable(self):
        unit = self._make_unit()
        assert callable(unit)


# ===========================================================================
# setup() — model loading (mocked)
# ===========================================================================

class TestSetup:
    @patch("src.model_loader.ssdlite320_mobilenet_v3_large")
    @patch("src.model_loader.SSDLite320_MobileNet_V3_Large_Weights")
    @patch("src.model_loader.settings")
    def test_setup_returns_inference_unit(self, mock_settings, MockWeights, MockModel):
        mock_settings.model_weights_gcs_path = None
        mock_weights_instance = MagicMock()
        mock_weights_instance.meta = {"categories": CATEGORIES}
        MockWeights.COCO_V1 = mock_weights_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        MockModel.return_value = mock_model_instance

        unit = setup("cpu")
        assert isinstance(unit, InferenceUnit)

    @patch("src.model_loader.ssdlite320_mobilenet_v3_large")
    @patch("src.model_loader.SSDLite320_MobileNet_V3_Large_Weights")
    @patch("src.model_loader.settings")
    def test_setup_calls_model_eval(self, mock_settings, MockWeights, MockModel):
        mock_settings.model_weights_gcs_path = None
        mock_weights_instance = MagicMock()
        mock_weights_instance.meta = {"categories": CATEGORIES}
        MockWeights.COCO_V1 = mock_weights_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        MockModel.return_value = mock_model_instance

        setup("cpu")
        mock_model_instance.eval.assert_called_once()

    @patch("src.model_loader.ssdlite320_mobilenet_v3_large")
    @patch("src.model_loader.SSDLite320_MobileNet_V3_Large_Weights")
    @patch("src.model_loader.settings")
    def test_setup_uses_coco_v1_weights(self, mock_settings, MockWeights, MockModel):
        mock_settings.model_weights_gcs_path = None
        mock_weights_instance = MagicMock()
        mock_weights_instance.meta = {"categories": CATEGORIES}
        MockWeights.COCO_V1 = mock_weights_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        MockModel.return_value = mock_model_instance

        setup("cpu")
        MockModel.assert_called_once_with(weights=mock_weights_instance)

    @patch("src.model_loader.ssdlite320_mobilenet_v3_large")
    @patch("src.model_loader.SSDLite320_MobileNet_V3_Large_Weights")
    @patch("src.model_loader.settings")
    def test_setup_gcs_path_none_uses_pretrained(self, mock_settings, MockWeights, MockModel):
        mock_settings.model_weights_gcs_path = None
        mock_weights_instance = MagicMock()
        mock_weights_instance.meta = {"categories": CATEGORIES}
        MockWeights.COCO_V1 = mock_weights_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        MockModel.return_value = mock_model_instance

        unit = setup("cpu")
        assert isinstance(unit, InferenceUnit)
        MockModel.assert_called_once_with(weights=mock_weights_instance)


# ===========================================================================
# GCS download logic (Task 6)
# ===========================================================================

class TestDownloadFromGcs:
    @patch("src.model_loader.settings")
    @patch("src.model_loader.ssdlite320_mobilenet_v3_large")
    def test_successful_download(self, MockSSD, mock_settings, tmp_path):
        """Mock GCS client, verify files exist locally after download."""
        mock_settings.gcs_weights_dir = str(tmp_path / "weights")

        mock_blob = MagicMock()

        def fake_download(path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text("fake")

        mock_blob.download_to_filename.side_effect = fake_download

        mock_bucket = MagicMock()
        mock_bucket.blob.return_value = mock_blob

        mock_client = MagicMock()
        mock_client.bucket.return_value = mock_bucket

        with patch("google.cloud.storage.Client", return_value=mock_client):
            local_dir = _download_from_gcs("gs://my-bucket/models/v1/")

        assert (local_dir / "weights.pt").exists()
        assert (local_dir / "class_names.json").exists()

    @patch("src.model_loader.settings")
    def test_inaccessible_bucket_raises(self, mock_settings, tmp_path):
        """Mock NotFound, verify clear error message."""
        mock_settings.gcs_weights_dir = str(tmp_path / "weights")
        from google.cloud.exceptions import NotFound

        mock_client = MagicMock()
        mock_bucket = MagicMock()
        mock_blob = MagicMock()
        mock_blob.download_to_filename.side_effect = NotFound("Bucket not found")
        mock_bucket.blob.return_value = mock_blob
        mock_client.bucket.return_value = mock_bucket

        with patch("google.cloud.storage.Client", return_value=mock_client):
            with pytest.raises(RuntimeError, match="Cannot access GCS path"):
                _download_from_gcs("gs://missing-bucket/prefix/")

    @patch("src.model_loader.settings")
    def test_forbidden_access_raises(self, mock_settings, tmp_path):
        """Mock Forbidden, verify clear error message."""
        mock_settings.gcs_weights_dir = str(tmp_path / "weights")
        from google.api_core.exceptions import Forbidden

        mock_client = MagicMock()
        mock_bucket = MagicMock()
        mock_blob = MagicMock()
        mock_blob.download_to_filename.side_effect = Forbidden("Access denied")
        mock_bucket.blob.return_value = mock_blob
        mock_client.bucket.return_value = mock_bucket

        with patch("google.cloud.storage.Client", return_value=mock_client):
            with pytest.raises(RuntimeError, match="Cannot access GCS path"):
                _download_from_gcs("gs://private-bucket/prefix/")

    def test_invalid_gcs_uri_in_config(self):
        """Validate that non-gs:// URI is rejected at config level."""
        from src.config import Settings
        with pytest.raises(ValueError, match="must be a valid gs:// URI"):
            Settings(
                confidence_threshold=0.5,
                url_fetch_timeout=10,
                max_batch_size=100,
                max_payload_size=20_971_520,
                max_image_resolution=4096,
                model_weights_gcs_path="https://not-gcs.com/bucket",
            )


# ===========================================================================
# Weight loading from local files (Task 7)
# ===========================================================================

class TestLoadWeightsFromLocal:
    def test_valid_state_dict_and_class_names(self, tmp_path):
        """Load a valid state dict and class-name mapping JSON."""
        import json as json_mod
        categories = ["__background__", "cat", "dog"]

        # Save class names
        (tmp_path / "class_names.json").write_text(json_mod.dumps(categories))

        # Create a real model to get a valid state dict
        real_model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=len(categories))
        torch.save(real_model.state_dict(), str(tmp_path / "weights.pt"))

        model, loaded_cats = _load_weights_from_local(tmp_path)
        assert loaded_cats == categories
        assert isinstance(model, torch.nn.Module)

    def test_mismatched_state_dict_raises(self, tmp_path):
        """State dict with wrong keys should raise RuntimeError."""
        import json as json_mod
        categories = ["__background__", "cat"]
        (tmp_path / "class_names.json").write_text(json_mod.dumps(categories))

        # Save a bogus state dict
        torch.save({"bogus.key": torch.zeros(1)}, str(tmp_path / "weights.pt"))

        with pytest.raises(RuntimeError, match="incompatible"):
            _load_weights_from_local(tmp_path)

    def test_missing_class_names_raises(self, tmp_path):
        """Missing class_names.json should raise RuntimeError."""
        torch.save({}, str(tmp_path / "weights.pt"))

        with pytest.raises(RuntimeError, match="Class-name mapping file not found"):
            _load_weights_from_local(tmp_path)

    def test_inference_unit_same_interface(self, tmp_path):
        """InferenceUnit from GCS path has same interface as pretrained path."""
        import json as json_mod
        categories = ["__background__", "person"]
        (tmp_path / "class_names.json").write_text(json_mod.dumps(categories))

        real_model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=len(categories))
        torch.save(real_model.state_dict(), str(tmp_path / "weights.pt"))

        model, cats = _load_weights_from_local(tmp_path)
        unit = InferenceUnit(model=model, categories=cats, device=torch.device("cpu"))
        assert callable(unit)
        # Empty input works
        assert unit([], confidence_threshold=0.5) == []

    def test_corrupt_weight_file_raises(self, tmp_path):
        """Invalid weight file should raise RuntimeError."""
        import json as json_mod
        categories = ["__background__", "cat"]
        (tmp_path / "class_names.json").write_text(json_mod.dumps(categories))
        (tmp_path / "weights.pt").write_text("not a valid pytorch file")

        with pytest.raises(RuntimeError, match="Failed to load weight file"):
            _load_weights_from_local(tmp_path)

    def test_malformed_json_class_names_raises(self, tmp_path):
        """Truncated/malformed class_names.json should raise RuntimeError with context."""
        import json as json_mod
        categories = ["__background__", "cat"]
        (tmp_path / "class_names.json").write_text("[ not valid json }")
        torch.save({}, str(tmp_path / "weights.pt"))

        with pytest.raises(RuntimeError, match="Failed to parse class_names.json"):
            _load_weights_from_local(tmp_path)

    def test_empty_categories_list_raises(self, tmp_path):
        """Empty class_names.json array should raise RuntimeError."""
        import json as json_mod
        (tmp_path / "class_names.json").write_text("[]")
        torch.save({}, str(tmp_path / "weights.pt"))

        with pytest.raises(RuntimeError, match="must start with"):
            _load_weights_from_local(tmp_path)

    def test_categories_require_background_entry(self, tmp_path):
        (tmp_path / "class_names.json").write_text('["cat", "dog"]')
        torch.save({}, str(tmp_path / "weights.pt"))

        with pytest.raises(RuntimeError, match="must start with"):
            _load_weights_from_local(tmp_path)

    def test_model_returned_on_cpu(self, tmp_path):
        """_load_weights_from_local returns model on CPU; setup() owns device placement."""
        import json as json_mod
        categories = ["__background__", "cat", "dog"]
        (tmp_path / "class_names.json").write_text(json_mod.dumps(categories))

        real_model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=len(categories))
        torch.save(real_model.state_dict(), str(tmp_path / "weights.pt"))

        model, _ = _load_weights_from_local(tmp_path)
        # Model should be on CPU (no device placement in this function)
        assert next(model.parameters()).device.type == "cpu"
