"""Application settings.

Configuration is layered, highest priority first:

1. Explicit keyword arguments (tests only)
2. Process environment variables  (``GLMOCR_PORT=9000``)
3. ``.env`` in the project root
4. ``config/settings.json``
5. Defaults declared below

Every key is prefixed ``GLMOCR_`` in the environment but written without the
prefix in ``settings.json``.  Deployment-specific values (model location, port,
API keys) therefore live in ``.env`` on each machine and never enter git.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    JsonConfigSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

# .../GLM-OCR/app/core/config.py -> .../GLM-OCR
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DType = Literal["auto", "float32", "bfloat16", "float16"]
Device = Literal["auto", "cuda", "cpu"]


def _resolve(value: str | Path) -> Path:
    """Make *value* absolute, interpreting relative paths from the repo root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GLMOCR_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        json_file=str(PROJECT_ROOT / "config" / "settings.json"),
        json_file_encoding="utf-8",
        extra="ignore",
        # We deliberately use ``model_*`` field names; silence pydantic's
        # protected-namespace warning rather than renaming the domain concept.
        protected_namespaces=(),
    )

    # ---------------------------------------------------------------- service
    app_name: str = "GLM-OCR Service"
    # Bumped for the /v1/extract PDF support and its additive `page` field.
    app_version: str = "1.1.0"
    environment: Literal["development", "staging", "production"] = "production"
    host: str = "0.0.0.0"
    port: int = 8081
    root_path: str = ""

    # ------------------------------------------------------------------- auth
    # Comma-separated. Empty disables authentication (fine behind a firewall).
    api_keys: str = ""
    cors_origins: str = "*"

    # ------------------------------------------------------------------ model
    # Either a local directory (preferred in production) or a Hugging Face
    # repo id, which triggers a download into ``hf_home`` on first use.
    model_path: str = "zai-org/GLM-OCR"
    model_revision: str = "main"
    hf_home: Path = Path("data/hf-cache")
    trust_remote_code: bool = False
    # "auto" picks cuda when a GPU is visible, else cpu. Pin it explicitly to
    # fail loudly rather than silently fall back to CPU on a GPU host where the
    # driver or torch build is wrong - a 25x slowdown is easy to miss otherwise.
    device: Device = "auto"
    # "auto" resolves per device: bfloat16 on cuda, float32 on cpu.
    # On CPU, bfloat16 only pays off on Xeons with AMX (Sapphire Rapids and
    # newer) and is slower elsewhere. On any modern GPU it is the right choice -
    # half the memory and materially faster than float32.
    torch_dtype: DType = "auto"
    # CPU only: 0 means "use every physical core". Ignored on cuda.
    torch_num_threads: int = 0
    preload_model: bool = True

    # -------------------------------------------------------------- inference
    max_new_tokens: int = 4096
    # One CPU inference already saturates every core; queue instead of thrash.
    max_concurrency: int = 1
    inference_timeout_seconds: int = 900

    # ------------------------------------------------------------------ input
    max_upload_mb: int = 25
    max_image_side: int = 3072
    max_pdf_pages: int = 50
    pdf_render_dpi: int = 200

    # ------------------------------------------------------------------ paths
    uploads_dir: Path = Path("data/uploads")
    outputs_dir: Path = Path("data/outputs")
    temp_dir: Path = Path("data/temp")
    logs_dir: Path = Path("logs")
    save_uploads: bool = False
    save_outputs: bool = False

    # ---------------------------------------------------------------- logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: str = "glm-ocr.log"
    log_max_bytes: int = 10 * 1024 * 1024
    log_backup_count: int = 10
    log_json: bool = False

    # --------------------------------------------------------------- plumbing
    @field_validator(
        "hf_home", "uploads_dir", "outputs_dir", "temp_dir", "logs_dir", mode="after"
    )
    @classmethod
    def _absolutise(cls, value: Path) -> Path:
        return _resolve(value)

    @field_validator("max_concurrency", "port", "max_upload_mb", mode="after")
    @classmethod
    def _must_be_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            JsonConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

    # -------------------------------------------------------- derived helpers
    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key_list)

    @property
    def model_is_local(self) -> bool:
        return Path(self.model_path).expanduser().is_dir()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def log_path(self) -> Path:
        return self.logs_dir / self.log_file

    @property
    def effective_num_threads(self) -> int:
        return self.torch_num_threads or (os.cpu_count() or 1)

    def ensure_directories(self) -> None:
        """Create the writable directories the service depends on."""
        for directory in (
            self.uploads_dir,
            self.outputs_dir,
            self.temp_dir,
            self.logs_dir,
            self.hf_home,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
