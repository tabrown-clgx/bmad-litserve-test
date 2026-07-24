"""Model loader — GCS download, model instantiation, class-name mapping, and inference unit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import PIL.Image
import torch
import torchvision.transforms.functional as F
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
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

_TARGET = 320
_PAD_COLOR = (114, 114, 114)


def _letterbox(image: PIL.Image.Image) -> tuple[torch.Tensor, float, float, int, int]:
    """Resize image to 320×320 with letterboxing (gray padding).

    Returns:
        tensor: CHW float tensor in [0, 1] ready for the model
        scale_x: realized horizontal resize scale factor
        scale_y: realized vertical resize scale factor
        pad_left: horizontal padding in pixels
        pad_top:  vertical padding in pixels
    """
    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError("Image dimensions must be positive")

    scale = min(_TARGET / w, _TARGET / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    scale_x = new_w / w
    scale_y = new_h / h

    resized = image.resize((new_w, new_h), PIL.Image.BILINEAR)

    canvas = PIL.Image.new("RGB", (_TARGET, _TARGET), _PAD_COLOR)
    pad_left = (_TARGET - new_w) // 2
    pad_top = (_TARGET - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))

    tensor = F.to_tensor(canvas)  # [0, 1] float, CHW
    return tensor, scale_x, scale_y, pad_left, pad_top


# ---------------------------------------------------------------------------
# Postprocessing helpers
# ---------------------------------------------------------------------------

def _postprocess(
    raw_outputs: list[dict],
    meta: list[tuple[int, int, float, float, int, int]],  # (orig_w, orig_h, scale_x, scale_y, pad_left, pad_top)
    confidence_threshold: float,
    categories: list[str],
) -> list[list[Detection]]:
    """Map raw model outputs back to original image coordinates.

    raw_outputs: list of dicts with 'boxes' (N,4 pixel in 320-space),
                 'labels' (N,), 'scores' (N,) — one dict per image.
    """
    results: list[list[Detection]] = []
    for output, (orig_w, orig_h, scale_x, scale_y, pad_left, pad_top) in zip(raw_outputs, meta):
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

            x_min_320, y_min_320, x_max_320, y_max_320 = box.tolist()

            # Reverse letterbox using the realized resize scale, then normalize.
            x_min = max(0.0, min(1.0, (x_min_320 - pad_left) / scale_x / orig_w))
            y_min = max(0.0, min(1.0, (y_min_320 - pad_top) / scale_y / orig_h))
            x_max = max(0.0, min(1.0, (x_max_320 - pad_left) / scale_x / orig_w))
            y_max = max(0.0, min(1.0, (y_max_320 - pad_top) / scale_y / orig_h))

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
    """Wraps the SSDLite model and exposes a single callable interface."""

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

        # Preprocess
        tensors: list[torch.Tensor] = []
        meta: list[tuple[int, int, float, float, int, int]] = []
        for img in images:
            orig_w, orig_h = img.size
            tensor, scale_x, scale_y, pad_left, pad_top = _letterbox(img)
            tensors.append(tensor.to(self._device))
            meta.append((orig_w, orig_h, scale_x, scale_y, pad_left, pad_top))

        # Inference — SSDLite expects list[Tensor] (CHW), not a batched tensor
        with torch.no_grad():
            raw_outputs = self._model(tensors)

        return _postprocess(raw_outputs, meta, confidence_threshold, self._categories)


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
        model = ssdlite320_mobilenet_v3_large(weights=None, num_classes=len(categories))
        model.load_state_dict(state_dict)
    except Exception as exc:
        raise RuntimeError(
            f"Weight file is incompatible with ssdlite320_mobilenet_v3_large architecture — {exc}"
        ) from exc

    model.eval()

    return model, categories


# ---------------------------------------------------------------------------
# setup() — model loading (AC: #1)
# ---------------------------------------------------------------------------

def setup(device: str) -> InferenceUnit:
    """Load SSDLite320-MobileNetV3 and return an InferenceUnit.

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
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model.eval()

    target_device = torch.device(device)
    model = model.to(target_device)

    categories: list[str] = weights.meta["categories"]

    return InferenceUnit(model=model, categories=categories, device=target_device)
