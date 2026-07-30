"""Request contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# Mirrors app.services.ocr_service.TASK_PROMPTS.
OcrTask = Literal["text", "formula", "table"]


class Base64OcrRequest(BaseModel):
    """OCR a single image supplied inline, for callers that cannot post files."""

    image: str = Field(
        description="Base64-encoded image. A 'data:image/png;base64,' prefix is fine.",
    )
    task: OcrTask = Field(
        default="text",
        description="text = full page, formula = LaTeX, table = structured markup.",
    )
    max_new_tokens: int | None = Field(
        default=None,
        ge=16,
        le=32768,
        description="Overrides GLMOCR_MAX_NEW_TOKENS for this request.",
    )
    prompt: str | None = Field(
        default=None,
        description="Replaces the task prompt entirely. For advanced use.",
    )

    @field_validator("image")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("image must not be empty")
        return value


class Base64ExtractRequest(BaseModel):
    """Pull named fields out of a document image as JSON."""

    image: str = Field(description="Base64-encoded image.")
    schema_: dict[str, Any] = Field(
        alias="schema",
        description=(
            "JSON skeleton to fill in, e.g. "
            '{"invoice_no": "", "total": "", "vendor": {"name": "", "gstin": ""}}'
        ),
    )
    instruction: str | None = Field(
        default=None,
        description=(
            "Overrides the model card's default extraction instruction "
            "('请按下列JSON格式输出图中信息:')."
        ),
    )
    max_new_tokens: int | None = Field(default=None, ge=16, le=32768)

    model_config = {"populate_by_name": True}

    @field_validator("schema_")
    @classmethod
    def _schema_not_empty(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not value:
            raise ValueError("schema must contain at least one field")
        return value
