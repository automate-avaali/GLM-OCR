"""GLM-OCR model loading and lifecycle.

One process holds exactly one copy of the weights. Loading is guarded by a lock
so a burst of first requests cannot start several loads in parallel and blow up
memory.

GLM-OCR is 0.9B parameters (CogViT vision encoder + a 0.5B GLM decoder), which
is roughly 3.6 GB resident in float32 — comfortable on a CPU-only box.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_DTYPES = {
    "auto": "auto",
    "float32": "float32",
    "bfloat16": "bfloat16",
    "float16": "float16",
}


@dataclass
class ModelBundle:
    """A loaded processor + model pair, plus the facts we report over HTTP."""

    processor: Any
    model: Any
    source: str
    dtype: str
    device: str
    num_threads: int
    load_seconds: float
    parameter_count: int
    transformers_version: str
    torch_version: str
    model_class: str
    accelerator: dict[str, Any] = field(default_factory=dict)
    loaded_at: float = field(default_factory=time.time)


class ModelManager:
    """Owns the singleton :class:`ModelBundle`."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._bundle: ModelBundle | None = None
        self._lock = threading.Lock()
        self._load_error: str | None = None

    # ------------------------------------------------------------------ state
    @property
    def is_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def bundle(self) -> ModelBundle:
        """Return the loaded bundle, loading it first if necessary."""
        if self._bundle is None:
            self.load()
        assert self._bundle is not None  # load() raises rather than returning None
        return self._bundle

    # ----------------------------------------------------------------- loading
    def load(self, *, force: bool = False) -> ModelBundle:
        with self._lock:
            if self._bundle is not None and not force:
                return self._bundle

            settings = self._settings
            self._configure_threads(settings)

            started = time.perf_counter()
            source = self._resolve_source(settings)
            logger.info(
                "Loading GLM-OCR from %s (dtype=%s, threads=%d)",
                source,
                settings.torch_dtype,
                settings.effective_num_threads,
            )

            try:
                bundle = self._build_bundle(settings, source, started)
            except Exception as exc:  # noqa: BLE001 - surfaced via /health/ready
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Model load failed")
                raise

            self._bundle = bundle
            self._load_error = None
            logger.info(
                "GLM-OCR ready: %.1fM params, %s, %s, %.1fs",
                bundle.parameter_count / 1e6,
                bundle.dtype,
                bundle.device,
                bundle.load_seconds,
            )
            return bundle

    def _build_bundle(
        self, settings: Settings, source: str, started: float
    ) -> ModelBundle:
        import torch
        import transformers
        from transformers import AutoProcessor

        model_cls, model_cls_name = _resolve_model_class()

        common: dict[str, Any] = {}
        if settings.trust_remote_code:
            common["trust_remote_code"] = True
        if not settings.model_is_local:
            common["revision"] = settings.model_revision

        device = _resolve_device(settings.device)
        dtype = _resolve_dtype(settings.torch_dtype, device)

        processor = AutoProcessor.from_pretrained(source, **common)

        model = _from_pretrained_with_dtype(
            model_cls, source, dtype=dtype, extra=common
        )
        model.to(device)
        model.eval()

        return ModelBundle(
            processor=processor,
            model=model,
            source=source,
            dtype=str(next(model.parameters()).dtype).replace("torch.", ""),
            device=str(next(model.parameters()).device),
            num_threads=torch.get_num_threads(),
            load_seconds=time.perf_counter() - started,
            parameter_count=sum(p.numel() for p in model.parameters()),
            transformers_version=transformers.__version__,
            torch_version=torch.__version__,
            model_class=model_cls_name,
            accelerator=_accelerator_info(device),
        )

    def unload(self) -> None:
        """Drop the weights and reclaim the memory."""
        with self._lock:
            if self._bundle is None:
                return
            was_cuda = self._bundle.device.startswith("cuda")
            self._bundle = None
            import gc

            gc.collect()
            if was_cuda:
                # Python's collector does not return VRAM to the driver; torch
                # holds it in its caching allocator until told otherwise.
                import torch

                torch.cuda.empty_cache()
            logger.info("GLM-OCR unloaded")

    # ----------------------------------------------------------------- helpers
    def _resolve_source(self, settings: Settings) -> str:
        """Return a local directory when one exists, else the HF repo id."""
        candidate = Path(settings.model_path).expanduser()
        if candidate.is_dir():
            return str(candidate)
        # A path-looking value that does not exist is a configuration mistake,
        # not a repo id — fail loudly instead of hitting the network.
        if candidate.is_absolute() or os.sep in settings.model_path:
            raise FileNotFoundError(
                f"GLMOCR_MODEL_PATH points at {candidate}, which does not exist. "
                "Run scripts/download_model.py or fix the path."
            )
        return settings.model_path

    @staticmethod
    def _configure_threads(settings: Settings) -> None:
        """Set CPU thread counts. Harmless but pointless on a GPU host."""
        import torch

        threads = settings.effective_num_threads
        torch.set_num_threads(threads)
        # Inter-op parallelism competes with intra-op on a small model; keep it
        # at 1. Raises if the pool is already initialised by an earlier load,
        # which is harmless — the setting is process-wide and already applied.
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(1)
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(threads))

    def info(self) -> dict[str, Any]:
        settings = self._settings
        payload: dict[str, Any] = {
            "loaded": self.is_loaded,
            "configured_model_path": settings.model_path,
            "model_is_local": settings.model_is_local,
            "configured_device": settings.device,
            "configured_dtype": settings.torch_dtype,
            "configured_threads": settings.effective_num_threads,
            "cpu_count": os.cpu_count(),
            "load_error": self._load_error,
        }
        if self._bundle is not None:
            b = self._bundle
            payload.update(
                {
                    "source": b.source,
                    "model_class": b.model_class,
                    "dtype": b.dtype,
                    "device": b.device,
                    "torch_threads": b.num_threads,
                    "parameters": b.parameter_count,
                    "parameters_millions": round(b.parameter_count / 1e6, 1),
                    "load_seconds": round(b.load_seconds, 2),
                    "transformers_version": b.transformers_version,
                    "torch_version": b.torch_version,
                    "loaded_at": b.loaded_at,
                    "accelerator": b.accelerator,
                }
            )
        return payload


def _resolve_device(configured: str) -> str:
    """Turn the ``device`` setting into a concrete torch device string.

    ``auto`` falls back to CPU when no GPU is visible. Pinning ``cuda``
    explicitly raises instead, which is what you want on a GPU host: a silent
    CPU fallback is a ~25x slowdown that is easy to deploy without noticing.
    """
    import torch

    available = torch.cuda.is_available()
    if configured == "cpu":
        return "cpu"
    if configured == "cuda":
        if not available:
            raise RuntimeError(
                "GLMOCR_DEVICE=cuda but torch reports no CUDA device. Check "
                "`nvidia-smi`, and that torch was installed with CUDA support: "
                "python -c \"import torch; print(torch.version.cuda)\" should not "
                "print None."
            )
        return "cuda"

    if available:
        return "cuda"
    logger.info("No CUDA device visible; running on CPU.")
    return "cpu"


def _resolve_dtype(configured: str, device: str) -> str:
    """Pick a concrete dtype. ``auto`` means bfloat16 on GPU, float32 on CPU.

    Never passes "auto" through to ``from_pretrained``: transformers would then
    honour the checkpoint's own dtype, which is bfloat16 — catastrophically slow
    on a CPU without AMX.
    """
    if configured != "auto":
        return configured
    return "bfloat16" if device == "cuda" else "float32"


def _accelerator_info(device: str) -> dict[str, Any]:
    """GPU name and memory, for ``/v1/info``. Empty on CPU."""
    if device != "cuda":
        return {}
    import torch

    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    return {
        "name": props.name,
        "total_memory_gb": round(props.total_memory / 1024**3, 1),
        "compute_capability": f"{props.major}.{props.minor}",
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
    }


def _resolve_model_class() -> tuple[Any, str]:
    """Prefer the dedicated GLM-OCR class, fall back to the auto class.

    ``GlmOcrForConditionalGeneration`` landed in transformers 5.3. The auto class
    resolves to the same weights and keeps us working on either side of that.
    """
    import transformers

    for name in ("GlmOcrForConditionalGeneration", "AutoModelForImageTextToText"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls, name
    raise ImportError(
        "Installed transformers exposes neither GlmOcrForConditionalGeneration nor "
        "AutoModelForImageTextToText. Upgrade with: pip install -U 'transformers>=5.3'"
    )


def _from_pretrained_with_dtype(
    model_cls: Any, source: str, *, dtype: str, extra: dict[str, Any]
) -> Any:
    """``from_pretrained`` across the ``torch_dtype`` -> ``dtype`` rename.

    transformers 5.x takes ``dtype``; 4.x took ``torch_dtype``. Try the modern
    spelling first and fall back rather than pinning ourselves to one line.
    """
    try:
        return model_cls.from_pretrained(source, dtype=dtype, **extra)
    except TypeError:
        logger.debug("dtype= rejected, retrying with torch_dtype=")
        return model_cls.from_pretrained(source, torch_dtype=dtype, **extra)


# Module-level singleton used by the API layer.
model_manager = ModelManager()
