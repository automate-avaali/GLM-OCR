"""API key authentication.

Authentication is opt-in: with no ``GLMOCR_API_KEYS`` configured the dependency
is a no-op, which keeps local development frictionless. Set the variable on the
server and every request must then carry ``X-API-Key``.
"""

from __future__ import annotations

import secrets

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import Settings, get_settings

API_KEY_HEADER = "X-API-Key"

_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def require_api_key(
    provided: str | None = Security(_api_key_header),
    settings: Settings = Depends(get_settings),
) -> None:
    """Reject the request unless it carries a configured API key."""
    if not settings.auth_enabled:
        return

    if not provided:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Missing {API_KEY_HEADER} header.",
        )

    # compare_digest on every candidate so a wrong key costs the same time as
    # a right one.
    if not any(secrets.compare_digest(provided, k) for k in settings.api_key_list):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Invalid API key."
        )
