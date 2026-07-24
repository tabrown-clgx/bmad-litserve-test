"""Unit tests for input_resolver module."""

from __future__ import annotations

import base64
import io
import urllib.error
from unittest.mock import MagicMock, patch

import PIL.Image
import pytest

from src.config import load_settings
from src.input_resolver import (
    ErrorResult,
    ImageResult,
    ResolvedInput,
    resolve_inputs,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (100, 80), mode: str = "RGB") -> bytes:
    """Create a small valid image and return its bytes."""
    img = PIL.Image.new(mode, size)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _encode_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _settings(**overrides):
    """Return a fresh Settings with optional env-var overrides."""
    import os
    env_backup = {}
    mapping = {
        "url_fetch_timeout": "URL_FETCH_TIMEOUT",
        "max_image_resolution": "MAX_IMAGE_RESOLUTION",
        "max_payload_size": "MAX_PAYLOAD_SIZE",
    }
    for key, val in overrides.items():
        env_key = mapping.get(key, key.upper())
        env_backup[env_key] = os.environ.get(env_key)
        os.environ[env_key] = str(val)
    try:
        return load_settings()
    finally:
        for env_key, old in env_backup.items():
            if old is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = old


# ---------------------------------------------------------------------------
# Task 1: Data type sanity
# ---------------------------------------------------------------------------


def test_image_result_fields():
    img = PIL.Image.new("RGB", (10, 10))
    r = ImageResult(index=0, image=img)
    assert r.index == 0
    assert r.image is img


def test_error_result_fields():
    r = ErrorResult(index=1, error_type="invalid_image", message="bad")
    assert r.index == 1
    assert r.error_type == "invalid_image"
    assert r.message == "bad"


# ---------------------------------------------------------------------------
# Task 2: Base64 decoding (AC #1, #2)
# ---------------------------------------------------------------------------


def test_valid_base64_jpeg_returns_image_result():
    b64 = _encode_b64(_make_image_bytes("JPEG"))
    results = resolve_inputs([b64])
    assert len(results) == 1
    assert isinstance(results[0], ImageResult)
    assert results[0].index == 0
    assert results[0].image.mode == "RGB"


def test_valid_base64_png_returns_image_result():
    b64 = _encode_b64(_make_image_bytes("PNG"))
    results = resolve_inputs([b64])
    assert isinstance(results[0], ImageResult)
    assert results[0].image.mode == "RGB"


def test_malformed_base64_returns_error_result():
    results = resolve_inputs(["not-valid-base64!!!"])
    assert len(results) == 1
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "invalid_image"
    assert results[0].index == 0


def test_non_image_base64_returns_error_result():
    # Valid base64 but not an image
    b64 = _encode_b64(b"This is just plain text, not an image file")
    results = resolve_inputs([b64])
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "invalid_image"


# ---------------------------------------------------------------------------
# Task 3: URL fetching (AC #3, #4)
# ---------------------------------------------------------------------------


def test_valid_url_returns_image_result():
    img_bytes = _make_image_bytes("JPEG")
    mock_resp = MagicMock()
    mock_resp.read.return_value = img_bytes
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("src.input_resolver._is_public_url", return_value=True), patch(
        "src.input_resolver._open_url", return_value=mock_resp
    ) as mock_open:
        results = resolve_inputs(["https://example.com/image.jpg"])
        mock_open.assert_called_once()

    assert isinstance(results[0], ImageResult)
    assert results[0].index == 0
    assert results[0].image.mode == "RGB"


def test_unreachable_url_returns_error_result():
    with patch(
        "src.input_resolver._open_url",
        side_effect=urllib.error.URLError("Connection refused"),
    ):
        results = resolve_inputs(["https://unreachable.invalid/img.jpg"])

    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "fetch_failed"
    assert results[0].index == 0


def test_url_non_image_content_returns_error_result():
    mock_resp = MagicMock()
    mock_resp.read.return_value = b"<html>Not an image</html>"
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("src.input_resolver._is_public_url", return_value=True), patch(
        "src.input_resolver._open_url", return_value=mock_resp
    ):
        results = resolve_inputs(["https://example.com/page.html"])

    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "fetch_failed"


def test_url_timeout_returns_error_result():
    with patch(
        "src.input_resolver._open_url",
        side_effect=TimeoutError("timed out"),
    ):
        results = resolve_inputs(["https://slow.example.com/img.jpg"])

    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "fetch_failed"


def test_url_uses_configured_timeout():
    img_bytes = _make_image_bytes("JPEG")
    mock_resp = MagicMock()
    mock_resp.read.return_value = img_bytes
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)

    cfg = _settings(url_fetch_timeout=5)

    with patch("src.input_resolver._is_public_url", return_value=True), patch(
        "src.input_resolver._open_url", return_value=mock_resp
    ) as mock_open:
        resolve_inputs(["https://example.com/img.jpg"], settings=cfg)
        assert mock_open.call_args.args == ("https://example.com/img.jpg", 5)


# ---------------------------------------------------------------------------
# Task 4: Resolution check (AC #6)
# ---------------------------------------------------------------------------


def test_oversized_image_returns_error_result():
    b64 = _encode_b64(_make_image_bytes("JPEG", size=(5000, 5000)))
    results = resolve_inputs([b64])
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "image_too_large"
    assert "5000x5000" in results[0].message


def test_oversized_single_dimension_returns_error():
    b64 = _encode_b64(_make_image_bytes("JPEG", size=(5000, 100)))
    results = resolve_inputs([b64])
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "image_too_large"


def test_max_resolution_image_passes():
    b64 = _encode_b64(_make_image_bytes("JPEG", size=(4096, 4096)))
    results = resolve_inputs([b64])
    assert isinstance(results[0], ImageResult)


def test_oversized_url_image_returns_error():
    img_bytes = _make_image_bytes("JPEG", size=(5000, 3000))
    mock_resp = MagicMock()
    mock_resp.read.return_value = img_bytes
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("src.input_resolver._is_public_url", return_value=True), patch(
        "src.input_resolver._open_url", return_value=mock_resp
    ):
        results = resolve_inputs(["https://example.com/huge.jpg"])

    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "image_too_large"


# ---------------------------------------------------------------------------
# Task 5: Mixed inputs and orchestrator (AC #5)
# ---------------------------------------------------------------------------


def test_mixed_base64_and_url_preserves_order():
    b64 = _encode_b64(_make_image_bytes("JPEG"))
    img_bytes = _make_image_bytes("PNG")

    mock_resp = MagicMock()
    mock_resp.read.return_value = img_bytes
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)

    with patch("src.input_resolver._is_public_url", return_value=True), patch(
        "src.input_resolver._open_url", return_value=mock_resp
    ):
        results = resolve_inputs([b64, "https://example.com/img.png", b64])

    assert len(results) == 3
    assert all(isinstance(r, ImageResult) for r in results)
    assert [r.index for r in results] == [0, 1, 2]


def test_empty_inputs_returns_empty_list():
    results = resolve_inputs([])
    assert results == []


# ---------------------------------------------------------------------------
# Image mode conversion (AC #1 detail)
# ---------------------------------------------------------------------------


def test_rgba_image_converted_to_rgb():
    b64 = _encode_b64(_make_image_bytes("PNG", mode="RGBA"))
    results = resolve_inputs([b64])
    assert isinstance(results[0], ImageResult)
    assert results[0].image.mode == "RGB"


def test_grayscale_image_converted_to_rgb():
    b64 = _encode_b64(_make_image_bytes("JPEG", mode="L"))
    results = resolve_inputs([b64])
    assert isinstance(results[0], ImageResult)
    assert results[0].image.mode == "RGB"


def test_palette_image_converted_to_rgb():
    # Create a P-mode image
    img = PIL.Image.new("P", (50, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = _encode_b64(buf.getvalue())
    results = resolve_inputs([b64])
    assert isinstance(results[0], ImageResult)
    assert results[0].image.mode == "RGB"


# ---------------------------------------------------------------------------
# Settings override
# ---------------------------------------------------------------------------


def test_custom_settings_max_resolution():
    cfg = _settings(max_image_resolution=100)
    b64 = _encode_b64(_make_image_bytes("JPEG", size=(200, 200)))
    results = resolve_inputs([b64], settings=cfg)
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "image_too_large"


def test_non_http_url_returns_fetch_error():
    results = resolve_inputs(["file:///etc/passwd"])
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "fetch_failed"


def test_private_url_returns_fetch_error():
    results = resolve_inputs(["http://127.0.0.1/image.jpg"])
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "fetch_failed"


def test_base64_payload_over_limit_returns_error():
    cfg = _settings(max_payload_size=10)
    results = resolve_inputs([_encode_b64(_make_image_bytes())], settings=cfg)
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "invalid_image"


def test_base64_decoded_payload_over_limit_returns_error():
    cfg = _settings(max_payload_size=1)
    results = resolve_inputs([_encode_b64(b"ab")], settings=cfg)
    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "invalid_image"


def test_url_payload_over_limit_returns_error():
    mock_resp = MagicMock()
    mock_resp.headers = {"Content-Length": "11"}
    mock_resp.__enter__ = MagicMock(return_value=mock_resp)
    mock_resp.__exit__ = MagicMock(return_value=False)
    cfg = _settings(max_payload_size=10)

    with patch("src.input_resolver._is_public_url", return_value=True), patch(
        "src.input_resolver._open_url", return_value=mock_resp
    ):
        results = resolve_inputs(["https://example.com/image.jpg"], settings=cfg)

    assert isinstance(results[0], ErrorResult)
    assert results[0].error_type == "fetch_failed"
