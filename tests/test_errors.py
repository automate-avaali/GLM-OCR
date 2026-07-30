"""Error-response contract.

The documented troubleshooting flow is "quote the request_id" - so the id in
the error body must be the same one in the X-Request-ID header and in the log.
An earlier version read the *inbound* header, which meant every error from a
client that did not send one reported "-", making correlation impossible.
"""

from __future__ import annotations

import pytest

ERROR_KEYS = {"error", "detail", "request_id"}


def _cases(client):
    """(label, response) for each error class the API can produce."""
    return [
        ("404", client.get("/v1/nope")),
        ("422", client.post("/v1/ocr", data={"task": "text"})),
        ("400", client.post("/v1/ocr/base64", json={"image": "not base64", "task": "text"})),
    ]


@pytest.mark.parametrize("label", ["404", "422", "400"])
def test_error_body_has_the_documented_shape(client, label):
    response = dict(_cases(client))[label]
    body = response.json()
    assert set(body) >= ERROR_KEYS, f"{label} body missing keys: {ERROR_KEYS - set(body)}"
    assert body["detail"], f"{label} has an empty detail"


@pytest.mark.parametrize("label", ["404", "422", "400"])
def test_error_request_id_matches_the_header(client, label):
    """The regression this module exists for."""
    response = dict(_cases(client))[label]
    header_id = response.headers.get("X-Request-ID")
    assert header_id, "X-Request-ID header is missing"
    assert response.json()["request_id"] == header_id
    assert response.json()["request_id"] != "-", "request_id fell back to the placeholder"


def test_client_supplied_request_id_is_honoured(client):
    """Callers can pass their own id to correlate with their logs."""
    mine = "caller-trace-0001"
    response = client.get("/v1/nope", headers={"X-Request-ID": mine})
    assert response.headers["X-Request-ID"] == mine
    assert response.json()["request_id"] == mine


def test_error_categories_are_distinguishable(client):
    """Clients switch on 'error', so the categories must stay stable."""
    assert client.get("/v1/nope").json()["error"] == "http_error"
    assert client.post("/v1/ocr", data={"task": "text"}).json()["error"] == "validation_error"


def test_validation_detail_is_a_list_of_field_errors(client):
    """422 detail is structured, unlike the string detail on 4xx http errors."""
    detail = client.post("/v1/ocr", data={"task": "text"}).json()["detail"]
    assert isinstance(detail, list) and detail
    assert "loc" in detail[0] and "msg" in detail[0]


def test_auth_errors_carry_a_usable_request_id(png_bytes):
    """401/403 are raised by a dependency, before the route runs."""
    import os

    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app

    os.environ["GLMOCR_API_KEYS"] = "known-key"
    get_settings.cache_clear()
    try:
        with TestClient(create_app()) as authed:
            for headers, expected in (({}, 401), ({"X-API-Key": "nope"}, 403)):
                response = authed.post(
                    "/v1/ocr",
                    files={"file": ("p.png", png_bytes, "image/png")},
                    data={"task": "text"},
                    headers=headers,
                )
                assert response.status_code == expected
                body = response.json()
                assert body["request_id"] == response.headers["X-Request-ID"]
                assert body["request_id"] != "-"
    finally:
        os.environ.pop("GLMOCR_API_KEYS", None)
        get_settings.cache_clear()
