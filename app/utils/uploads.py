"""Upload intake helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException, UploadFile, status

from app.core.logging import get_logger

logger = get_logger(__name__)

_CHUNK = 1024 * 1024


async def read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read *upload* fully, refusing anything over *max_bytes*.

    Streamed in chunks rather than via ``UploadFile.read()`` so an oversized
    body is rejected without first materialising it in memory.
    """
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(_CHUNK):
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"Upload exceeds the {max_bytes // (1024 * 1024)} MB limit. "
                    "Raise GLMOCR_MAX_UPLOAD_MB or send fewer pages."
                ),
            )
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="The uploaded file is empty."
        )
    return b"".join(chunks)


def safe_stem(filename: str | None, fallback: str = "upload") -> str:
    """Strip any directory component and dangerous characters from *filename*."""
    if not filename:
        return fallback
    stem = Path(filename).stem or fallback
    cleaned = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem)
    return cleaned[:80] or fallback


def archive(data: bytes, directory: Path, filename: str | None, request_id: str) -> Path:
    """Persist an upload for audit/debugging. Returns the path written."""
    directory.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename).suffix.lower() if filename else ".bin"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    target = directory / f"{stamp}_{request_id}_{safe_stem(filename)}{suffix}"
    target.write_bytes(data)
    logger.debug("Archived upload to %s", target)
    return target


def write_output(text: str, directory: Path, filename: str | None, request_id: str) -> Path:
    """Persist an OCR result alongside the archived upload."""
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    target = directory / f"{stamp}_{request_id}_{safe_stem(filename)}.md"
    target.write_text(text, encoding="utf-8")
    return target
