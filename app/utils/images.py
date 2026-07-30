"""Image intake: validation, decoding and downscaling."""

from __future__ import annotations

import base64
import binascii
import io
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.core.logging import get_logger

logger = get_logger(__name__)

# Pillow refuses images above this many pixels as a decompression-bomb guard.
# 3072x3072 pages are fine; this only stops absurd inputs.
Image.MAX_IMAGE_PIXELS = 200_000_000

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_IMAGE_MIMETYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/bmp",
    "image/tiff",
}
PDF_MIMETYPES = {"application/pdf"}


class UnsupportedMediaError(ValueError):
    """The upload is not an image we can decode."""


def is_pdf(filename: str | None, content_type: str | None) -> bool:
    if content_type and content_type.split(";")[0].strip().lower() in PDF_MIMETYPES:
        return True
    return bool(filename) and Path(filename).suffix.lower() == ".pdf"


def decode_image(data: bytes, *, max_side: int) -> Image.Image:
    """Decode *data* into an RGB image, downscaled to *max_side*."""
    if not data:
        raise UnsupportedMediaError("Empty upload.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except UnidentifiedImageError as exc:
        raise UnsupportedMediaError(
            "Could not decode the upload as an image. Supported: "
            + ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        ) from exc
    except Image.DecompressionBombError as exc:
        raise UnsupportedMediaError("Image is too large to process.") from exc

    return downscale(image.convert("RGB"), max_side=max_side)


def decode_base64_image(payload: str, *, max_side: int) -> Image.Image:
    """Decode a base64 string, tolerating a ``data:image/png;base64,`` prefix."""
    cleaned = payload.strip()
    if cleaned.startswith("data:"):
        _, _, cleaned = cleaned.partition(",")
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise UnsupportedMediaError("Malformed base64 image data.") from exc
    return decode_image(raw, max_side=max_side)


def downscale(image: Image.Image, *, max_side: int) -> Image.Image:
    """Shrink *image* so its longest edge is at most *max_side* pixels.

    Vision-token count grows with area, so this is the single biggest lever on
    CPU latency. Upscaling is never done — it adds cost without adding detail.
    """
    if max_side <= 0:
        return image
    longest = max(image.size)
    if longest <= max_side:
        return image

    scale = max_side / longest
    new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    logger.debug("Downscaling %s -> %s", image.size, new_size)
    return image.resize(new_size, Image.Resampling.LANCZOS)


def describe(image: Image.Image) -> dict[str, int]:
    return {"width": image.width, "height": image.height}
