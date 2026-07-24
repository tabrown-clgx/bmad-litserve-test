"""Input resolver — base64 decoding and URL fetching for image inputs (AD-1)."""

from __future__ import annotations

import base64
import binascii
import http.client
import ipaddress
import io
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

import PIL.Image

from src.config import settings as _default_settings
from src.config import Settings

# ---------------------------------------------------------------------------
# Data types (AD-1, AD-3)
# ---------------------------------------------------------------------------


@dataclass
class ImageResult:
    """Successfully resolved image input."""

    index: int
    image: PIL.Image.Image


@dataclass
class ErrorResult:
    """Failed image input with structured error info."""

    index: int
    error_type: str  # "invalid_image" | "fetch_failed" | "image_too_large"
    message: str


ResolvedInput = ImageResult | ErrorResult


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _check_resolution(image: PIL.Image.Image, index: int, max_resolution: int) -> ErrorResult | None:
    """Return ErrorResult if image exceeds max resolution, else None."""
    w, h = image.size
    if w > max_resolution or h > max_resolution:
        return ErrorResult(
            index=index,
            error_type="image_too_large",
            message=f"Image {w}x{h} exceeds {max_resolution}x{max_resolution}",
        )
    return None


def _public_address(url: str) -> str | None:
    """Return a public address for an HTTP(S) URL, if one is available."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None

    try:
        addresses = socket.getaddrinfo(parsed.hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return None

    public_addresses = [address[4][0] for address in addresses if ipaddress.ip_address(address[4][0]).is_global]
    return public_addresses[0] if len(public_addresses) == len(addresses) else None


def _is_public_url(url: str) -> bool:
    """Return whether URL uses HTTP(S) and resolves only to public addresses."""
    return _public_address(url) is not None


def _open_url(url: str, timeout: int):
    """Open a public HTTP(S) URL, validating every redirect target."""
    address = _public_address(url)
    if address is None:
        raise urllib.error.URLError("URL must resolve to a public HTTP(S) address")

    class _PinnedHTTPConnection(http.client.HTTPConnection):
        def connect(self):
            self.sock = self._create_connection((address, self.port), self.timeout, self.source_address)

    class _PinnedHTTPSConnection(http.client.HTTPSConnection):
        def connect(self):
            self.sock = self._create_connection((address, self.port), self.timeout, self.source_address)
            self.sock = self._context.wrap_socket(self.sock, server_hostname=self.host)

    class _PinnedHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(_PinnedHTTPConnection, req)

    class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(_PinnedHTTPSConnection, req, context=self._context)

    class _PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if not _is_public_url(newurl):
                raise urllib.error.HTTPError(newurl, code, "Unsafe redirect target", headers, fp)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _PinnedHTTPHandler(),
        _PinnedHTTPSHandler(),
        _PublicRedirectHandler(),
    ).open(url, timeout=timeout)


def _resolve_base64(data: str, index: int, max_resolution: int, max_payload_size: int) -> ResolvedInput:
    """Decode a base64 string to a PIL Image."""
    if len(data) > ((max_payload_size + 2) // 3) * 4:
        return ErrorResult(index=index, error_type="invalid_image", message="Image payload exceeds the allowed size")

    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return ErrorResult(index=index, error_type="invalid_image", message="Base64 data is invalid")

    if len(raw) > max_payload_size:
        return ErrorResult(index=index, error_type="invalid_image", message="Image payload exceeds the allowed size")

    try:
        image = PIL.Image.open(io.BytesIO(raw))
        oversize = _check_resolution(image, index, max_resolution)
        if oversize is not None:
            return oversize
        image.load()  # force full decode to catch truncated data
        return ImageResult(index=index, image=image.convert("RGB"))
    except Exception:
        return ErrorResult(index=index, error_type="invalid_image", message="Image data is invalid")


def _resolve_url(url: str, index: int, timeout: int, max_resolution: int, max_payload_size: int) -> ResolvedInput:
    """Fetch an image from a URL."""
    try:
        with _open_url(url, timeout) as resp:
            content_length = resp.headers.get("Content-Length")
            if content_length is not None and int(content_length) > max_payload_size:
                return ErrorResult(index=index, error_type="fetch_failed", message="Image payload exceeds the allowed size")
            raw = resp.read(max_payload_size + 1)
            if len(raw) > max_payload_size:
                return ErrorResult(index=index, error_type="fetch_failed", message="Image payload exceeds the allowed size")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        return ErrorResult(index=index, error_type="fetch_failed", message="URL fetch failed")

    try:
        image = PIL.Image.open(io.BytesIO(raw))
        oversize = _check_resolution(image, index, max_resolution)
        if oversize is not None:
            return oversize
        image.load()
        return ImageResult(index=index, image=image.convert("RGB"))
    except Exception:
        return ErrorResult(index=index, error_type="fetch_failed", message="URL returned invalid image data")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve_inputs(inputs: list[str], settings: Settings | None = None) -> list[ResolvedInput]:
    """Resolve a list of image input strings (base64 or URL) to typed results.

    Args:
        inputs: List of base64-encoded strings or URLs.
        settings: Optional Settings override (defaults to module-level singleton).

    Returns:
        List of ResolvedInput in original index order.
    """
    cfg = settings if settings is not None else _default_settings

    results: list[ResolvedInput] = []
    for index, entry in enumerate(inputs):
        if "://" in entry:
            results.append(_resolve_url(
                entry, index, cfg.url_fetch_timeout, cfg.max_image_resolution, cfg.max_payload_size
            ))
        else:
            results.append(_resolve_base64(entry, index, cfg.max_image_resolution, cfg.max_payload_size))

    return results
