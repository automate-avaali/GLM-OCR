"""Test fixtures.

The whole suite runs without model weights: ``preload_model`` is switched off
and the inference layer is stubbed, so CI needs neither 2 GB of downloads nor
minutes of CPU time.
"""

from __future__ import annotations

import base64
import io
import os

import pytest

# Must be set before app.core.config is imported anywhere.
os.environ["GLMOCR_PRELOAD_MODEL"] = "false"
os.environ["GLMOCR_ENVIRONMENT"] = "development"
os.environ["GLMOCR_API_KEYS"] = ""
os.environ["GLMOCR_SAVE_UPLOADS"] = "false"
os.environ["GLMOCR_SAVE_OUTPUTS"] = "false"


@pytest.fixture(scope="session")
def app():
    from app.core.config import get_settings
    from app.main import create_app

    get_settings.cache_clear()
    return create_app()


@pytest.fixture
def client(app):
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def png_bytes() -> bytes:
    """A small valid PNG."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (320, 120), "white")
    ImageDraw.Draw(image).text((20, 50), "HELLO 12345", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def png_base64(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode("ascii")


@pytest.fixture
def pdf_bytes() -> bytes:
    """A real 3-page PDF, built with the same library the service renders with."""
    import pymupdf

    doc = pymupdf.open()
    for number in (1, 2, 3):
        page = doc.new_page(width=595, height=842)  # A4 points
        page.insert_text((72, 100), f"PAGE {number} CONTENT", fontsize=24)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def fake_ocr(monkeypatch):
    """Replace inference with a deterministic stub.

    Returns the list of prompts it was called with, so tests can assert the
    right prompt reached the model without running the model.
    """
    from app.services import ocr_service

    seen: list[str] = []

    def _fake_run(image, prompt, *, max_new_tokens=None, settings=None, manager=None):
        seen.append(prompt)
        is_extraction = "JSON" in prompt or "格式" in prompt
        text = '{"invoice_no": "INV-1", "total": "100"}' if is_extraction else "HELLO 12345"
        return ocr_service.OcrResult(
            text=text,
            prompt=prompt,
            prompt_tokens=17,
            completion_tokens=9,
            seconds=0.05,
            truncated=False,
            image_width=image.width,
            image_height=image.height,
        )

    monkeypatch.setattr(ocr_service, "run_ocr", _fake_run)
    return seen
