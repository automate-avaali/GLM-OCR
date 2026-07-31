"""API tests that do not need the model weights."""

from __future__ import annotations

import json

import pytest


# ------------------------------------------------------------------- health
def test_health_is_up_without_the_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]


def test_readiness_is_503_until_the_model_loads(client):
    response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False


def test_info_reports_tasks_and_limits(client):
    body = client.get("/v1/info").json()
    assert set(body["supported_tasks"]) == {"text", "formula", "table", "extract"}
    assert body["limits"]["max_upload_mb"] >= 1
    assert body["model"]["loaded"] is False


def test_every_response_carries_a_request_id(client):
    response = client.get("/health")
    assert response.headers["X-Request-ID"]
    assert float(response.headers["X-Process-Time-Ms"]) >= 0


# ---------------------------------------------------------------------- ocr
def test_ocr_image_returns_text(client, png_bytes, fake_ocr):
    response = client.post(
        "/v1/ocr",
        files={"file": ("page.png", png_bytes, "image/png")},
        data={"task": "text"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["text"] == "HELLO 12345"
    assert body["page_count"] == 1
    assert body["pages"][0]["width"] == 320
    assert fake_ocr == ["Text Recognition:"]


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        ("text", "Text Recognition:"),
        ("formula", "Formula Recognition:"),
        ("table", "Table Recognition:"),
    ],
)
def test_task_maps_to_the_documented_prompt(client, png_bytes, fake_ocr, task, expected):
    response = client.post(
        "/v1/ocr",
        files={"file": ("page.png", png_bytes, "image/png")},
        data={"task": task},
    )
    assert response.status_code == 200
    assert fake_ocr == [expected]


def test_prompt_override_replaces_the_task_prompt(client, png_bytes, fake_ocr):
    client.post(
        "/v1/ocr",
        files={"file": ("page.png", png_bytes, "image/png")},
        data={"task": "text", "prompt": "Read only the header:"},
    )
    assert fake_ocr == ["Read only the header:"]


def test_unknown_task_is_rejected(client, png_bytes):
    response = client.post(
        "/v1/ocr",
        files={"file": ("page.png", png_bytes, "image/png")},
        data={"task": "handwriting"},
    )
    assert response.status_code == 422


def test_non_image_upload_is_a_400(client):
    response = client.post(
        "/v1/ocr",
        files={"file": ("notes.txt", b"this is not an image", "text/plain")},
        data={"task": "text"},
    )
    assert response.status_code == 400
    assert "image" in response.json()["detail"].lower()


def test_empty_upload_is_a_400(client):
    response = client.post(
        "/v1/ocr",
        files={"file": ("empty.png", b"", "image/png")},
        data={"task": "text"},
    )
    assert response.status_code == 400


def test_base64_endpoint(client, png_base64, fake_ocr):
    response = client.post("/v1/ocr/base64", json={"image": png_base64, "task": "text"})
    assert response.status_code == 200, response.text
    assert response.json()["text"] == "HELLO 12345"


def test_base64_accepts_a_data_uri(client, png_base64, fake_ocr):
    response = client.post(
        "/v1/ocr/base64",
        json={"image": f"data:image/png;base64,{png_base64}", "task": "text"},
    )
    assert response.status_code == 200


def test_malformed_base64_is_a_400(client):
    response = client.post("/v1/ocr/base64", json={"image": "not base64 at all", "task": "text"})
    assert response.status_code == 400


# ------------------------------------------------------------------ extract
def test_extract_parses_the_model_json(client, png_bytes, fake_ocr):
    schema = {"invoice_no": "", "total": ""}
    response = client.post(
        "/v1/extract",
        files={"file": ("invoice.png", png_bytes, "image/png")},
        data={"schema": json.dumps(schema)},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["data"] == {"invoice_no": "INV-1", "total": "100"}
    assert body["parse_error"] is None
    # The schema must reach the model inside the prompt.
    assert "invoice_no" in fake_ocr[0]


def test_extract_rejects_invalid_schema_json(client, png_bytes, fake_ocr):
    response = client.post(
        "/v1/extract",
        files={"file": ("invoice.png", png_bytes, "image/png")},
        data={"schema": "{not json"},
    )
    assert response.status_code == 400


def test_extract_accepts_a_pdf_and_defaults_to_page_one(client, pdf_bytes, fake_ocr):
    response = client.post(
        "/v1/extract",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"schema": '{"a": ""}'},
    )
    assert response.status_code == 200, response.text
    assert response.json()["page"] == 1


def test_extract_can_target_a_specific_pdf_page(client, pdf_bytes, fake_ocr):
    response = client.post(
        "/v1/extract",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"schema": '{"a": ""}', "page": 3},
    )
    assert response.status_code == 200, response.text
    assert response.json()["page"] == 3


def test_extract_rejects_a_page_beyond_the_document(client, pdf_bytes, fake_ocr):
    response = client.post(
        "/v1/extract",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"schema": '{"a": ""}', "page": 9},
    )
    assert response.status_code == 400
    assert "has 3" in response.json()["detail"]


def test_extract_on_an_image_reports_page_one(client, png_bytes, fake_ocr):
    response = client.post(
        "/v1/extract",
        files={"file": ("p.png", png_bytes, "image/png")},
        data={"schema": '{"a": ""}'},
    )
    assert response.json()["page"] == 1


def test_extract_rejects_an_empty_schema(client, png_bytes, fake_ocr):
    """The base64 endpoint rejects {} via pydantic; the form path must match."""
    response = client.post(
        "/v1/extract",
        files={"file": ("p.png", png_bytes, "image/png")},
        data={"schema": "{}"},
    )
    assert response.status_code == 400
    assert "at least one field" in response.json()["detail"]


# --------------------------------------------------------------------- auth
def test_api_key_is_enforced_when_configured(monkeypatch, png_bytes):
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app

    monkeypatch.setenv("GLMOCR_API_KEYS", "secret-one,secret-two")
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as authed:
            files = {"file": ("page.png", png_bytes, "image/png")}
            assert authed.post("/v1/ocr", files=files, data={"task": "text"}).status_code == 401
            assert authed.post(
                "/v1/ocr",
                files={"file": ("page.png", png_bytes, "image/png")},
                data={"task": "text"},
                headers={"X-API-Key": "wrong"},
            ).status_code == 403
            # Health stays open so watchdogs keep working.
            assert authed.get("/health").status_code == 200
    finally:
        monkeypatch.delenv("GLMOCR_API_KEYS", raising=False)
        get_settings.cache_clear()
