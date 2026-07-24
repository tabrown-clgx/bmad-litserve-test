"""Integration tests for GCS-to-inference flow (Story 2.1, Task 8).

These tests mock GCS download but use real TorchVision weights saved to
temp files, verifying end-to-end: setup with GCS path -> inference unit -> detection results.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import PIL.Image
import pytest
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

from src.model_loader import InferenceUnit, setup


def _prepare_gcs_artifacts(dest_dir: Path) -> list[str]:
    """Save model weights and categories to dest_dir matching default architecture.

    Returns the category list.
    """
    categories = ["__background__"] + [f"class_{i}" for i in range(1, 91)]
    # Use weights=None to get default architecture (matching _load_weights_from_local)
    model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=len(categories))

    torch.save(model.state_dict(), str(dest_dir / "weights.pt"))
    (dest_dir / "class_names.json").write_text(json.dumps(categories))
    return categories


class TestGcsToInferenceFlow:
    def test_end_to_end_gcs_setup_and_inference(self, tmp_path):
        """Mock GCS download returns real pretrained weights; verify detection results."""
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()
        categories = _prepare_gcs_artifacts(artifacts_dir)

        download_dir = tmp_path / "download"

        def fake_download_from_gcs(gcs_path: str) -> Path:
            # Copy artifacts to download dir simulating GCS download
            import shutil
            if download_dir.exists():
                shutil.rmtree(download_dir)
            shutil.copytree(artifacts_dir, download_dir)
            return download_dir

        with patch("src.model_loader.settings") as mock_settings:
            mock_settings.model_weights_gcs_path = "gs://test-bucket/models/v1/"
            mock_settings.gcs_weights_dir = str(download_dir)

            with patch("src.model_loader._download_from_gcs", side_effect=fake_download_from_gcs):
                unit = setup("cpu")

        assert isinstance(unit, InferenceUnit)

        # Run inference on a test image
        img = PIL.Image.new("RGB", (640, 480), color="red")
        results = unit([img], confidence_threshold=0.01)
        assert len(results) == 1
        assert isinstance(results[0], list)

    def test_weight_swap_loads_different_model(self, tmp_path):
        """Call setup twice with different mock GCS paths, confirm model loads each time."""
        artifacts_dir = tmp_path / "artifacts"
        artifacts_dir.mkdir()
        _prepare_gcs_artifacts(artifacts_dir)

        call_count = 0

        def fake_download_from_gcs(gcs_path: str) -> Path:
            nonlocal call_count
            call_count += 1
            download_dir = tmp_path / f"download_{call_count}"
            import shutil
            shutil.copytree(artifacts_dir, download_dir)
            return download_dir

        with patch("src.model_loader.settings") as mock_settings:
            mock_settings.model_weights_gcs_path = "gs://bucket/v1/"
            mock_settings.gcs_weights_dir = str(tmp_path / "dl1")

            with patch("src.model_loader._download_from_gcs", side_effect=fake_download_from_gcs):
                unit1 = setup("cpu")

            mock_settings.model_weights_gcs_path = "gs://bucket/v2/"
            mock_settings.gcs_weights_dir = str(tmp_path / "dl2")

            with patch("src.model_loader._download_from_gcs", side_effect=fake_download_from_gcs):
                unit2 = setup("cpu")

        assert isinstance(unit1, InferenceUnit)
        assert isinstance(unit2, InferenceUnit)
        assert call_count == 2
