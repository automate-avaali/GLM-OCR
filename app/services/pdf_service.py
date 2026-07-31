"""PDF handling: render pages to images that GLM-OCR can read.

GLM-OCR is an image model, so a PDF is split into one rendered raster per page
and each page is OCR'd independently. Rendering happens through PyMuPDF, which
needs no external binaries — relevant on Windows Server, where Poppler-based
tooling is awkward to install.
"""

from __future__ import annotations

import io
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from PIL import Image

from app.core.logging import get_logger
from app.utils.images import downscale

logger = get_logger(__name__)


class PdfError(ValueError):
    """The PDF could not be opened or the requested pages do not exist."""


@dataclass
class RenderedPage:
    page_number: int  # 1-based, as printed on the document
    image: Image.Image


def _require_pymupdf() -> Any:
    try:
        import pymupdf  # noqa: PLC0415 - optional dependency, imported on demand
    except ImportError as exc:  # pragma: no cover - depends on install profile
        raise PdfError(
            "PDF support requires PyMuPDF. Install it with: pip install pymupdf"
        ) from exc
    return pymupdf


def parse_page_selection(selection: str | None, page_count: int) -> list[int]:
    """Turn ``"1,3,5-7"`` into ``[1, 3, 5, 6, 7]``.

    ``None`` or an empty string means every page. Out-of-range numbers are an
    error rather than being silently dropped, so a typo does not look like a
    successful partial result.
    """
    if not selection or not selection.strip():
        return list(range(1, page_count + 1))

    pages: list[int] = []
    for chunk in selection.split(","):
        piece = chunk.strip()
        if not piece:
            continue
        try:
            if "-" in piece:
                start_text, _, end_text = piece.partition("-")
                start, end = int(start_text), int(end_text)
                if start > end:
                    raise ValueError
                pages.extend(range(start, end + 1))
            else:
                pages.append(int(piece))
        except ValueError as exc:
            raise PdfError(
                f"Could not read {piece!r} as a page or range. Use e.g. '1,3,5-7'."
            ) from exc

    out_of_range = sorted({p for p in pages if p < 1 or p > page_count})
    if out_of_range:
        raise PdfError(
            f"Requested page(s) {out_of_range} but the document has {page_count}."
        )

    # De-duplicate while keeping the caller's order.
    seen: set[int] = set()
    return [p for p in pages if not (p in seen or seen.add(p))]


def page_count(data: bytes) -> int:
    pymupdf = _require_pymupdf()
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return doc.page_count
    except Exception as exc:  # noqa: BLE001 - pymupdf raises several types
        raise PdfError(f"Could not open the PDF: {exc}") from exc


@contextmanager
def _opened(data: bytes) -> Iterator[Any]:
    """Open *data* as a PDF, translating every failure into :class:`PdfError`."""
    pymupdf = _require_pymupdf()
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - pymupdf raises several types
        raise PdfError(f"Could not open the PDF: {exc}") from exc
    with doc:
        if doc.needs_pass:
            raise PdfError("The PDF is password protected.")
        yield doc


def plan_pages(
    data: bytes,
    *,
    selection: str | None = None,
    max_pages: int | None = None,
) -> list[int]:
    """Validate *selection* and return the page numbers to render.

    Separated from rendering so a bad range fails fast with a 400 before any
    rasterising happens. Opening a PDF only parses its index, so this is cheap.
    """
    with _opened(data) as doc:
        wanted = parse_page_selection(selection, doc.page_count)

    if max_pages is not None and len(wanted) > max_pages:
        raise PdfError(
            f"Requested {len(wanted)} pages but the limit is {max_pages}. "
            "Narrow the range with the 'pages' parameter."
        )
    return wanted


def render_page(data: bytes, *, page_number: int, dpi: int, max_side: int) -> RenderedPage:
    """Rasterise one page. *page_number* is 1-based."""
    with _opened(data) as doc:
        if page_number < 1 or page_number > doc.page_count:
            raise PdfError(
                f"Requested page {page_number} but the document has {doc.page_count}."
            )
        pixmap = doc.load_page(page_number - 1).get_pixmap(dpi=dpi, alpha=False)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        image.load()

    return RenderedPage(
        page_number=page_number,
        image=downscale(image.convert("RGB"), max_side=max_side),
    )


def iter_pages(
    data: bytes,
    page_numbers: Sequence[int],
    *,
    dpi: int,
    max_side: int,
) -> Iterator[RenderedPage]:
    """Yield the requested pages one at a time.

    Lazy on purpose. A rendered A4 page at 200 dpi is ~11 MB decoded, so
    materialising a 50-page document at once cost ~580 MB on top of the 3.6 GB
    of model weights - enough to exhaust a small instance. Yielding keeps one
    page resident while the caller OCRs it.
    """
    with _opened(data) as doc:
        for number in page_numbers:
            pixmap = doc.load_page(number - 1).get_pixmap(dpi=dpi, alpha=False)
            image = Image.open(io.BytesIO(pixmap.tobytes("png")))
            image.load()
            yield RenderedPage(
                page_number=number,
                image=downscale(image.convert("RGB"), max_side=max_side),
            )
    logger.info("Rendered %d PDF page(s) at %d dpi", len(page_numbers), dpi)
