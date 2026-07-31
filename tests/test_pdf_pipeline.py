"""PDF rendering and the multi-page OCR path.

These use a real PDF built by PyMuPDF rather than a stub, so the rendering code
is genuinely exercised - only inference is faked.
"""

from __future__ import annotations

import pytest

from app.services import pdf_service


# ------------------------------------------------------------------ rendering
def test_plan_pages_validates_without_rendering(pdf_bytes):
    assert pdf_service.plan_pages(pdf_bytes) == [1, 2, 3]
    assert pdf_service.plan_pages(pdf_bytes, selection="1,3") == [1, 3]
    assert pdf_service.plan_pages(pdf_bytes, selection="3,1") == [3, 1]


def test_plan_pages_enforces_the_page_cap(pdf_bytes):
    with pytest.raises(pdf_service.PdfError, match="limit is 2"):
        pdf_service.plan_pages(pdf_bytes, max_pages=2)


def test_plan_pages_rejects_out_of_range(pdf_bytes):
    with pytest.raises(pdf_service.PdfError, match="has 3"):
        pdf_service.plan_pages(pdf_bytes, selection="5")


def test_render_page_returns_an_rgb_image(pdf_bytes):
    rendered = pdf_service.render_page(pdf_bytes, page_number=2, dpi=100, max_side=4000)
    assert rendered.page_number == 2
    assert rendered.image.mode == "RGB"
    assert rendered.image.width > 100 and rendered.image.height > 100


def test_render_page_rejects_a_missing_page(pdf_bytes):
    with pytest.raises(pdf_service.PdfError, match="has 3"):
        pdf_service.render_page(pdf_bytes, page_number=4, dpi=100, max_side=4000)


def test_dpi_controls_output_size(pdf_bytes):
    small = pdf_service.render_page(pdf_bytes, page_number=1, dpi=72, max_side=9000)
    large = pdf_service.render_page(pdf_bytes, page_number=1, dpi=200, max_side=9000)
    assert large.image.width > small.image.width


def test_max_side_caps_the_longest_edge(pdf_bytes):
    rendered = pdf_service.render_page(pdf_bytes, page_number=1, dpi=300, max_side=500)
    assert max(rendered.image.size) == 500


def test_iter_pages_is_lazy(pdf_bytes):
    """Nothing should be rasterised until the caller iterates.

    This is the property that bounds memory: the OCR route renders one page,
    processes it, then renders the next.
    """
    generator = pdf_service.iter_pages(pdf_bytes, [1, 2, 3], dpi=100, max_side=4000)
    assert not hasattr(generator, "__len__")  # a generator, not a list

    seen = []
    for rendered in generator:
        seen.append(rendered.page_number)
        # Only ever one page in hand at a time.
        assert rendered.image.mode == "RGB"
    assert seen == [1, 2, 3]


def test_iter_pages_honours_order_and_selection(pdf_bytes):
    pages = list(pdf_service.iter_pages(pdf_bytes, [3, 1], dpi=72, max_side=4000))
    assert [p.page_number for p in pages] == [3, 1]


def test_password_protected_pdf_is_reported_clearly(pdf_bytes):
    import pymupdf

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    locked = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret")
    doc.close()

    with pytest.raises(pdf_service.PdfError, match="password protected"):
        pdf_service.plan_pages(locked)


def test_garbage_is_not_mistaken_for_a_pdf():
    with pytest.raises(pdf_service.PdfError, match="Could not open"):
        pdf_service.plan_pages(b"this is not a pdf at all")


# ------------------------------------------------------------------- the API
def test_ocr_pdf_returns_every_page(client, pdf_bytes, fake_ocr):
    response = client.post(
        "/v1/ocr",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"task": "text"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["page_count"] == 3
    assert [p["page"] for p in body["pages"]] == [1, 2, 3]
    assert len(fake_ocr) == 3


def test_ocr_pdf_page_selection(client, pdf_bytes, fake_ocr):
    response = client.post(
        "/v1/ocr",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"task": "text", "pages": "3,1"},
    )
    body = response.json()
    assert [p["page"] for p in body["pages"]] == [3, 1]
    assert len(fake_ocr) == 2


def test_ocr_pdf_joins_pages_with_a_form_feed(client, pdf_bytes, fake_ocr):
    body = client.post(
        "/v1/ocr",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"task": "text"},
    ).json()
    assert body["text"].count("\f") == 2  # three pages, two separators
    assert body["text"].split("\n\f\n") == [p["text"] for p in body["pages"]]


def test_bad_page_range_fails_before_any_inference(client, pdf_bytes, fake_ocr):
    """A 400 must cost nothing - no page should have been sent to the model."""
    response = client.post(
        "/v1/ocr",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        data={"task": "text", "pages": "9"},
    )
    assert response.status_code == 400
    assert fake_ocr == []


def test_corrupt_pdf_is_a_400_not_a_500(client, fake_ocr):
    response = client.post(
        "/v1/ocr",
        files={"file": ("doc.pdf", b"%PDF-1.4 truncated garbage", "application/pdf")},
        data={"task": "text"},
    )
    assert response.status_code == 400
    assert fake_ocr == []
