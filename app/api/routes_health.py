"""Liveness, readiness and introspection endpoints.

These are deliberately unauthenticated so a load balancer or Windows service
watchdog can poll them without holding a key.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.core.config import Settings, get_settings
from app.models.loader import model_manager
from app.schemas.response import HealthResponse, InfoResponse, ReadyResponse
from app.services.ocr_service import TASK_PROMPTS

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Answers as soon as the process is up — does not touch the model."""
    return HealthResponse(
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )


@router.get("/health/ready", response_model=ReadyResponse, summary="Readiness probe")
async def ready(response: Response) -> ReadyResponse:
    """503 until the weights are resident, so traffic is not sent too early."""
    loaded = model_manager.is_loaded
    if not loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadyResponse(
        ready=loaded,
        model_loaded=loaded,
        detail=model_manager.load_error
        or (None if loaded else "Model is not loaded yet."),
    )


@router.get("/v1/info", response_model=InfoResponse, summary="Runtime configuration")
async def info(settings: Settings = Depends(get_settings)) -> InfoResponse:
    return InfoResponse(
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        auth_enabled=settings.auth_enabled,
        supported_tasks=[*TASK_PROMPTS, "extract"],
        limits={
            "max_upload_mb": settings.max_upload_mb,
            "max_image_side": settings.max_image_side,
            "max_pdf_pages": settings.max_pdf_pages,
            "pdf_render_dpi": settings.pdf_render_dpi,
            "max_new_tokens": settings.max_new_tokens,
            "max_concurrency": settings.max_concurrency,
            "inference_timeout_seconds": settings.inference_timeout_seconds,
        },
        model=model_manager.info(),
    )
