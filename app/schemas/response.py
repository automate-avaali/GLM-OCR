"""Response contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.services.ocr_service import OcrResult


class PageResult(BaseModel):
    page: int = Field(description="1-based page number; always 1 for single images.")
    text: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    truncated: bool = Field(
        description="True if generation stopped at the token limit or deadline "
        "rather than finishing naturally."
    )
    width: int
    height: int

    @classmethod
    def from_result(cls, result: OcrResult, page: int = 1) -> PageResult:
        return cls(
            page=page,
            text=result.text,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            seconds=result.seconds,
            truncated=result.truncated,
            width=result.image_width,
            height=result.image_height,
        )


class OcrResponse(BaseModel):
    request_id: str
    filename: str | None = None
    task: str
    prompt: str
    page_count: int
    text: str = Field(description="All pages joined, separated by a form feed.")
    pages: list[PageResult]
    total_seconds: float
    truncated: bool


class ExtractResponse(BaseModel):
    request_id: str
    filename: str | None = None
    page: int = Field(
        default=1,
        description="Which page the fields came from. Always 1 for images.",
    )
    data: dict[str, Any] | None = Field(
        default=None, description="Parsed JSON, or null if the model's output "
        "could not be parsed — inspect raw_text in that case."
    )
    raw_text: str
    parse_error: str | None = None
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    truncated: bool


class HealthResponse(BaseModel):
    status: str = "ok"
    service: str
    version: str
    environment: str


class ReadyResponse(BaseModel):
    ready: bool
    model_loaded: bool
    detail: str | None = None

    model_config = {"protected_namespaces": ()}


class InfoResponse(BaseModel):
    service: str
    version: str
    environment: str
    auth_enabled: bool
    supported_tasks: list[str]
    limits: dict[str, Any]
    model: dict[str, Any]

    model_config = {"protected_namespaces": ()}


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str
