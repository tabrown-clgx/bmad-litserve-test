"""Model loader — GCS download, model instantiation, class-name mapping, and inference unit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import PIL.Image
import torch
import torchvision.transforms.functional as F
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
)

from src.config import settings

# ---------------------------------------------------------------------------
# Detection contract (AD-2, Consistency Conventions)
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    bbox: list[float]   # [x_min, y_min, x_max, y_max] normalized [0.0, 1.0]
    label: str          # COCO class name string
    score: float        # confidence score [0.0, 1.0]


# ---------------------------------------------------------------------------
# Preprocessing helpers
# ---------------------------------------------------------------------------


def _to_tensor(image: PIL.Image.Image) -> torch.Tensor:
    """Convert a PIL image to a CHW float tensor in [0, 1].

    FasterRCNN handles its own internal resizing, so no letterboxing is needed.

    Raises:
        ValueError: If image dimensions are not positive.
    """
    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError("Image dimensions must be positive")

    return F.to_tensor(image.convert("RGB"))  # CHW float [0, 1]


# ---------------------------------------------------------------------------
# Postprocessing helpers
# ---------------------------------------------------------------------------

def _postprocess(
    raw_outputs: list[dict],
    image_sizes: list[tuple[int, int]],  # (orig_w, orig_h) per image
    confidence_threshold: float,
    categories: list[str],
) -> list[list[Detection]]:
    """Map raw model outputs back to normalized [0, 1] coordinates.

    raw_outputs: list of dicts with 'boxes' (N,4 absolute pixel coords in
                 original image space), 'labels' (N,), 'scores' (N,).
    """
    results: list[list[Detection]] = []
    for output, (orig_w, orig_h) in zip(raw_outputs, image_sizes):
        detections: list[Detection] = []
        boxes = output["boxes"]    # Tensor[N, 4]
        labels = output["labels"]  # Tensor[N]
        scores = output["scores"]  # Tensor[N]

        for box, label_idx, score in zip(boxes, labels, scores):
            score_val = float(score)
            if not 0.0 <= score_val <= 1.0 or score_val < confidence_threshold:
                continue

            label_int = int(label_idx)
            if label_int <= 0 or label_int >= len(categories):
                continue  # background or out-of-range

            x_min_px, y_min_px, x_max_px, y_max_px = box.tolist()

            # Normalize to [0, 1] against the original image dimensions.
            x_min = max(0.0, min(1.0, x_min_px / orig_w))
            y_min = max(0.0, min(1.0, y_min_px / orig_h))
            x_max = max(0.0, min(1.0, x_max_px / orig_w))
            y_max = max(0.0, min(1.0, y_max_px / orig_h))

            detections.append(Detection(
                bbox=[x_min, y_min, x_max, y_max],
                label=categories[label_int],
                score=score_val,
            ))

        results.append(detections)
    return results


# ---------------------------------------------------------------------------
# Inference Unit
# ---------------------------------------------------------------------------

class InferenceUnit:
    """Wraps the FasterRCNN model and exposes a single callable interface."""

    def __init__(self, model: torch.nn.Module, categories: list[str], device: torch.device) -> None:
        self._model = model
        self._categories = categories
        self._device = device

    def __call__(
        self,
        images: list[PIL.Image.Image],
        confidence_threshold: float,
    ) -> list[list[Detection]]:
        # Task 5: empty input edge case
        if not images:
            return []

        # Preprocess — FasterRCNN handles its own resizing internally.
        tensors: list[torch.Tensor] = []
        image_sizes: list[tuple[int, int]] = []
        for img in images:
            orig_w, orig_h = img.size
            tensor = _to_tensor(img)
            tensors.append(tensor.to(self._device))
            image_sizes.append((orig_w, orig_h))

        # Inference — FasterRCNN expects list[Tensor] (CHW float [0,1])
        with torch.no_grad():
            raw_outputs = self._model(tensors)

        return _postprocess(raw_outputs, image_sizes, confidence_threshold, self._categories)


# ---------------------------------------------------------------------------
# GCS download (AD-2: all GCS logic stays in model_loader)
# ---------------------------------------------------------------------------

def _download_from_gcs(gcs_path: str) -> Path:
    """Download weight artifact and class-name mapping from a GCS prefix.

    Args:
        gcs_path: A gs:// URI pointing to a directory containing
                  ``weights.pt`` and ``class_names.json``.

    Returns:
        Local directory Path containing the downloaded files.

    Raises:
        RuntimeError: If the GCS path is inaccessible, missing, or download fails.
    """
    from google.api_core.exceptions import Forbidden
    from google.cloud.exceptions import NotFound
    from google.cloud.storage import Client

    local_dir = Path(settings.gcs_weights_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    # Parse gs://bucket/prefix
    path_no_scheme = gcs_path[len("gs://"):]
    parts = path_no_scheme.split("/", 1)
    bucket_name = parts[0]
    prefix = parts[1].rstrip("/") + "/" if len(parts) > 1 else ""

    required_files = ["weights.pt", "class_names.json"]

    try:
        client = Client()
        bucket = client.bucket(bucket_name)

        for filename in required_files:
            blob_path = f"{prefix}{filename}" if prefix else filename
            blob = bucket.blob(blob_path)
            local_path = local_dir / filename
            blob.download_to_filename(str(local_path))

    except NotFound as exc:
        raise RuntimeError(f"Cannot access GCS path: {gcs_path} — {exc}") from exc
    except Forbidden as exc:
        raise RuntimeError(f"Cannot access GCS path: {gcs_path} — {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"Cannot access GCS path: {gcs_path} — {exc}") from exc

    return local_dir


def _load_weights_from_local(local_dir: Path) -> tuple[torch.nn.Module, list[str]]:
    """Load model weights and class-name mapping from local files.

    Args:
        local_dir: Directory containing ``weights.pt`` and ``class_names.json``.

    Returns:
        Tuple of (model in eval mode on CPU, categories list).
        The caller is responsible for moving the model to the target device.

    Raises:
        RuntimeError: If weight file is corrupt or incompatible.
    """
    weights_path = local_dir / "weights.pt"
    class_names_path = local_dir / "class_names.json"

    # Load class names
    if not class_names_path.exists():
        raise RuntimeError(f"Class-name mapping file not found: {class_names_path}")

    try:
        with open(class_names_path) as f:
            categories: list[str] = json.load(f)
    except Exception as exc:
        raise RuntimeError(f"Failed to parse class_names.json: {class_names_path} — {exc}") from exc

    if not isinstance(categories, list) or not all(isinstance(c, str) for c in categories):
        raise RuntimeError("class_names.json must be a JSON array of strings")

    if len(categories) < 2 or categories[0] != "__background__":
        raise RuntimeError("class_names.json must start with '__background__' and include at least one class name")

    # Load state dict
    if not weights_path.exists():
        raise RuntimeError(f"Weight file not found: {weights_path}")

    try:
        state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to load weight file: {weights_path} — {exc}") from exc

    # Instantiate model and load state dict
    try:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, num_classes=len(categories))
        model.load_state_dict(state_dict)
    except Exception as exc:
        raise RuntimeError(
            f"Weight file is incompatible with fasterrcnn_mobilenet_v3_large_fpn architecture — {exc}"
        ) from exc

    model.eval()

    return model, categories


# ---------------------------------------------------------------------------
# setup() — model loading (AC: #1)
# ---------------------------------------------------------------------------

def setup(device: str) -> InferenceUnit:
    """Load FasterRCNN-MobileNetV3-Large-FPN and return an InferenceUnit.

    When ``settings.model_weights_gcs_path`` is set, downloads weights and
    class-name mapping from GCS.  Otherwise uses TorchVision pretrained
    COCO weights.

    Returns:
        InferenceUnit callable wrapping the loaded model.
    """
    if settings.model_weights_gcs_path:
        # GCS path flow
        local_dir = _download_from_gcs(settings.model_weights_gcs_path)
        model, categories = _load_weights_from_local(local_dir)
        target_device = torch.device(device)
        model = model.to(target_device)
        return InferenceUnit(model=model, categories=categories, device=target_device)

    # Pretrained weights flow (existing behavior)
    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
    model.eval()

    target_device = torch.device(device)
    model = model.to(target_device)

    categories: list[str] = weights.meta["categories"]

    return InferenceUnit(model=model, categories=categories, device=target_device)
