"""OCR endpoints."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from PIL import Image

from app.core.config import Settings, get_settings
from app.core.logging import get_logger, get_request_id
from app.core.security import require_api_key
from app.schemas.request import Base64ExtractRequest, Base64OcrRequest, OcrTask
from app.schemas.response import ExtractResponse, OcrResponse, PageResult
from app.services import pdf_service
from app.services.ocr_service import (
    OcrError,
    OcrResult,
    arun_ocr,
    arun_ocr_many,
    build_prompt,
)
from app.utils import uploads
from app.utils.images import UnsupportedMediaError, decode_base64_image, decode_image, is_pdf

logger = get_logger(__name__)

router = APIRouter(prefix="/v1", tags=["ocr"], dependencies=[Depends(require_api_key)])

# Pages are joined with a form feed: it is the conventional page separator and
# never appears in OCR output, so callers can split on it losslessly.
PAGE_SEPARATOR = "\n\f\n"


def _bad_request(exc: Exception) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


def _assemble(
    results: list[OcrResult],
    *,
    pages: list[int],
    task: str,
    prompt: str,
    filename: str | None,
) -> OcrResponse:
    page_results = [
        PageResult.from_result(result, page=number)
        for result, number in zip(results, pages, strict=True)
    ]
    return OcrResponse(
        request_id=get_request_id(),
        filename=filename,
        task=task,
        prompt=prompt,
        page_count=len(page_results),
        text=PAGE_SEPARATOR.join(p.text for p in page_results),
        pages=page_results,
        total_seconds=round(sum(p.seconds for p in page_results), 3),
        truncated=any(p.truncated for p in page_results),
    )


@router.post(
    "/ocr",
    response_model=OcrResponse,
    summary="OCR an image or PDF",
    description=(
        "Accepts a single image (png/jpg/webp/bmp/tiff) or a PDF. PDFs are "
        "rendered to images server-side and each page is OCR'd in turn."
    ),
)
async def ocr_file(
    file: UploadFile = File(description="Image or PDF to read."),
    task: OcrTask = Form(default="text"),
    pages: str | None = Form(
        default=None,
        description="PDF page selection, e.g. '1,3,5-7'. Ignored for images.",
    ),
    max_new_tokens: int | None = Form(default=None),
    prompt: str | None = Form(default=None, description="Overrides the task prompt."),
    settings: Settings = Depends(get_settings),
) -> OcrResponse:
    data = await uploads.read_limited(file, settings.max_upload_bytes)
    request_id = get_request_id()

    if settings.save_uploads:
        uploads.archive(data, settings.uploads_dir, file.filename, request_id)

    try:
        resolved_prompt = build_prompt(task, prompt_override=prompt)
    except OcrError as exc:
        raise _bad_request(exc) from exc

    images: list[Image.Image]
    page_numbers: list[int]

    if is_pdf(file.filename, file.content_type):
        try:
            rendered = pdf_service.render_pages(
                data,
                dpi=settings.pdf_render_dpi,
                max_side=settings.max_image_side,
                selection=pages,
                max_pages=settings.max_pdf_pages,
            )
        except pdf_service.PdfError as exc:
            raise _bad_request(exc) from exc
        images = [page.image for page in rendered]
        page_numbers = [page.page_number for page in rendered]
    else:
        try:
            images = [decode_image(data, max_side=settings.max_image_side)]
        except UnsupportedMediaError as exc:
            raise _bad_request(exc) from exc
        page_numbers = [1]

    logger.info(
        "OCR request: file=%s task=%s pages=%d", file.filename, task, len(images)
    )
    try:
        results = await arun_ocr_many(
            images, resolved_prompt, max_new_tokens=max_new_tokens, settings=settings
        )
    except OcrError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    response = _assemble(
        results,
        pages=page_numbers,
        task=task,
        prompt=resolved_prompt,
        filename=file.filename,
    )
    if settings.save_outputs:
        uploads.write_output(
            response.text, settings.outputs_dir, file.filename, request_id
        )
    return response


@router.post(
    "/ocr/base64",
    response_model=OcrResponse,
    summary="OCR a base64-encoded image",
)
async def ocr_base64(
    payload: Base64OcrRequest,
    settings: Settings = Depends(get_settings),
) -> OcrResponse:
    try:
        image = decode_base64_image(payload.image, max_side=settings.max_image_side)
        resolved_prompt = build_prompt(payload.task, prompt_override=payload.prompt)
    except (UnsupportedMediaError, OcrError) as exc:
        raise _bad_request(exc) from exc

    result = await arun_ocr(
        image,
        resolved_prompt,
        max_new_tokens=payload.max_new_tokens,
        settings=settings,
    )
    return _assemble(
        [result], pages=[1], task=payload.task, prompt=resolved_prompt, filename=None
    )


@router.post(
    "/extract",
    response_model=ExtractResponse,
    summary="Extract structured fields from a document image",
    description=(
        "Send a JSON skeleton in the 'schema' form field; the model fills it in. "
        "Example: {\"invoice_no\": \"\", \"total\": \"\", \"vendor\": {\"name\": \"\"}}"
    ),
)
async def extract_file(
    file: UploadFile = File(description="Image of the document."),
    # Sent as "schema" on the wire; named differently in Python because a field
    # literally called `schema` shadows a BaseModel attribute and warns.
    extract_schema: str = Form(
        alias="schema", description="JSON object of fields to extract."
    ),
    instruction: str | None = Form(default=None),
    max_new_tokens: int | None = Form(default=None),
    settings: Settings = Depends(get_settings),
) -> ExtractResponse:
    data = await uploads.read_limited(file, settings.max_upload_bytes)

    if is_pdf(file.filename, file.content_type):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Extraction takes a single image. Convert the page with /v1/ocr first.",
        )

    try:
        image = decode_image(data, max_side=settings.max_image_side)
        prompt = build_prompt("extract", schema=extract_schema, instruction=instruction)
    except (UnsupportedMediaError, OcrError) as exc:
        raise _bad_request(exc) from exc

    result = await arun_ocr(
        image, prompt, max_new_tokens=max_new_tokens, settings=settings
    )
    return _extract_response(result, file.filename)


@router.post(
    "/extract/base64",
    response_model=ExtractResponse,
    summary="Extract structured fields from a base64 image",
)
async def extract_base64(
    payload: Base64ExtractRequest,
    settings: Settings = Depends(get_settings),
) -> ExtractResponse:
    try:
        image = decode_base64_image(payload.image, max_side=settings.max_image_side)
        prompt = build_prompt(
            "extract", schema=payload.schema_, instruction=payload.instruction
        )
    except (UnsupportedMediaError, OcrError) as exc:
        raise _bad_request(exc) from exc

    result = await arun_ocr(
        image, prompt, max_new_tokens=payload.max_new_tokens, settings=settings
    )
    return _extract_response(result, None)


def _extract_response(result: OcrResult, filename: str | None) -> ExtractResponse:
    """Parse the model's JSON, keeping the raw text either way.

    A parse failure is reported as a 200 with ``data: null`` rather than a 5xx:
    the OCR itself succeeded and the caller can still use ``raw_text``.
    """
    data, parse_error = _parse_json(result.text)
    return ExtractResponse(
        request_id=get_request_id(),
        filename=filename,
        data=data,
        raw_text=result.text,
        parse_error=parse_error,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        seconds=result.seconds,
        truncated=result.truncated,
    )


def _parse_json(text: str) -> tuple[dict | None, str | None]:
    """Best-effort JSON parse, tolerating ```json fences and leading prose."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.split("\n", 1)[-1]
        if candidate.rstrip().endswith("```"):
            candidate = candidate.rstrip()[:-3]
    candidate = candidate.strip()

    if not candidate.startswith("{"):
        start, end = candidate.find("{"), candidate.rfind("}")
        if start == -1 or end <= start:
            return None, "No JSON object found in the model output."
        candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"

    if not isinstance(parsed, dict):
        return None, "The model returned JSON that is not an object."
    return parsed, None
