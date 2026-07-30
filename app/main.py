"""FastAPI application entrypoint.

Run in development:
    uvicorn app.main:app --host 0.0.0.0 --port 8081 --reload

Run in production (single worker — see the note on workers below):
    python -m app.main
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import routes_health, routes_ocr
from app.core.config import Settings, get_settings
from app.core.logging import (
    get_logger,
    get_request_id,
    new_request_id,
    set_request_id,
    setup_logging,
)
from app.models.loader import model_manager

logger = get_logger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"

DESCRIPTION = """
CPU-only OCR service around **GLM-OCR** (0.9B: CogViT vision encoder + GLM-0.5B decoder).

* `POST /v1/ocr` — image or PDF in, text/markdown out
* `POST /v1/extract` — fill a JSON skeleton from a document image
* `GET /health/ready` — 503 until the weights are resident

Set `X-API-Key` when `GLMOCR_API_KEYS` is configured on the server.
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = get_settings()
    settings.ensure_directories()
    setup_logging(settings)

    logger.info(
        "Starting %s v%s (env=%s, threads=%d, dtype=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.effective_num_threads,
        settings.torch_dtype,
    )

    if settings.preload_model:
        try:
            # Loading takes seconds and is pure CPU; keep it off the event loop.
            await anyio.to_thread.run_sync(model_manager.load)
        except Exception:  # noqa: BLE001
            # Start anyway: /health/ready reports the failure, which beats a
            # service that flaps and leaves the operator nothing to query.
            logger.error(
                "Startup model load failed — the service is up but not ready. "
                "See /health/ready for the reason."
            )
    else:
        logger.info("preload_model is off; the first request will load the weights.")

    try:
        yield
    finally:
        logger.info("Shutting down")
        model_manager.unload()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=DESCRIPTION,
        lifespan=lifespan,
        root_path=settings.root_path,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # noqa: ANN001, ANN202
        request_id = request.headers.get(REQUEST_ID_HEADER) or new_request_id()
        set_request_id(request_id)
        started = time.perf_counter()

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        # Health probes fire constantly; logging them buries the real traffic.
        if not request.url.path.startswith("/health"):
            logger.info(
                "%s %s -> %d in %.0fms",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):  # noqa: ANN001, ANN202
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "http_error",
                "detail": str(exc.detail),
                # get_request_id(), not the inbound header: the middleware
                # generates an id when the client does not supply one, and that
                # is the id in the log and in the X-Request-ID response header.
                # Reading the request header instead reported "-" on every error
                # from a client that did not send one - which is most of them.
                "request_id": get_request_id(),
            },
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):  # noqa: ANN001, ANN202
        return JSONResponse(
            # Literal 422 rather than the status constant: starlette renamed it
            # from ..._UNPROCESSABLE_ENTITY to ..._UNPROCESSABLE_CONTENT.
            status_code=422,
            content={
                "error": "validation_error",
                "detail": exc.errors(),
                # get_request_id(), not the inbound header: the middleware
                # generates an id when the client does not supply one, and that
                # is the id in the log and in the X-Request-ID response header.
                # Reading the request header instead reported "-" on every error
                # from a client that did not send one - which is most of them.
                "request_id": get_request_id(),
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception):  # noqa: ANN001, ANN202
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_error",
                "detail": f"{type(exc).__name__}: {exc}",
                # get_request_id(), not the inbound header: the middleware
                # generates an id when the client does not supply one, and that
                # is the id in the log and in the X-Request-ID response header.
                # Reading the request header instead reported "-" on every error
                # from a client that did not send one - which is most of them.
                "request_id": get_request_id(),
            },
        )

    app.include_router(routes_health.router)
    app.include_router(routes_ocr.router)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()


def main() -> None:
    """Serve with uvicorn using values from .env / settings.json."""
    import uvicorn

    settings = get_settings()
    # One worker only: each worker would load its own 3.6 GB copy of the weights
    # and then fight the others for the same cores. Scale with more machines, or
    # raise GLMOCR_MAX_CONCURRENCY if the box genuinely has spare cores.
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        workers=1,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
