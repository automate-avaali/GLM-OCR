"""GLM-OCR inference.

The public surface is :func:`run_ocr` (blocking, safe to call from a worker
thread) and :func:`arun_ocr` (async, serialises work through a semaphore).

CPU inference saturates every core, so requests are queued rather than run
concurrently — ``GLMOCR_MAX_CONCURRENCY`` controls how many are in flight.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anyio
from PIL import Image

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.models.loader import ModelManager, model_manager

logger = get_logger(__name__)

# Verbatim from the GLM-OCR model card: these exact strings select the task.
TASK_PROMPTS: dict[str, str] = {
    "text": "Text Recognition:",
    "formula": "Formula Recognition:",
    "table": "Table Recognition:",
}

# The model card's information-extraction instruction. It is Chinese in the
# official example and that is what the model was tuned against, so it is the
# default; pass ``instruction`` to override it.
EXTRACTION_INSTRUCTION = "请按下列JSON格式输出图中信息:"

# transformers accepts an in-memory PIL image under the "image" key on current
# releases; older ones only understood a path under "url". We start with the
# in-memory form and latch onto the temp-file path if the processor rejects it,
# so the fallback costs one failed call per process rather than one per request.
_use_tempfile_images = False


class OcrError(RuntimeError):
    """Inference failed for a reason worth showing the caller."""


@dataclass
class OcrResult:
    text: str
    prompt: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    truncated: bool
    image_width: int
    image_height: int

    @property
    def tokens_per_second(self) -> float:
        return round(self.completion_tokens / self.seconds, 2) if self.seconds else 0.0


# --------------------------------------------------------------------- prompts
def build_prompt(
    task: str,
    *,
    schema: dict[str, Any] | str | None = None,
    instruction: str | None = None,
    prompt_override: str | None = None,
) -> str:
    """Assemble the text half of the user message.

    ``task="extract"`` needs *schema*: a JSON skeleton whose keys are the fields
    to pull out, with empty-string values. The model is asked to fill it in.
    """
    if prompt_override:
        return prompt_override

    if task in TASK_PROMPTS:
        return TASK_PROMPTS[task]

    if task == "extract":
        if schema is None:
            raise OcrError("The 'extract' task requires a JSON schema.")
        if isinstance(schema, str):
            try:
                schema = json.loads(schema)
            except json.JSONDecodeError as exc:
                raise OcrError(f"schema is not valid JSON: {exc.msg}") from exc
        if not isinstance(schema, dict):
            raise OcrError("schema must be a JSON object, e.g. {\"invoice_no\": \"\"}.")
        # The base64 endpoint rejects {} via a pydantic validator; the form
        # endpoint passes a raw string, so the same check has to live here or an
        # empty schema would be silently accepted and produce nothing useful.
        if not schema:
            raise OcrError(
                "schema must contain at least one field, e.g. {\"invoice_no\": \"\"}."
            )
        rendered = json.dumps(schema, indent=4, ensure_ascii=False)
        return f"{instruction or EXTRACTION_INSTRUCTION}\n{rendered}"

    raise OcrError(
        f"Unknown task {task!r}. Expected one of: "
        + ", ".join([*TASK_PROMPTS, "extract"])
    )


def _image_content(image: Image.Image, tmpdir: Path | None) -> dict[str, Any]:
    if not _use_tempfile_images:
        return {"type": "image", "image": image}
    # Not a context manager on purpose: the file must outlive this call so the
    # processor can read it. run_ocr() deletes it in its finally block.
    handle = tempfile.NamedTemporaryFile(  # noqa: SIM115
        suffix=".png", dir=str(tmpdir) if tmpdir else None, delete=False
    )
    handle.close()
    image.save(handle.name, format="PNG")
    return {"type": "image", "url": handle.name}


def _build_messages(
    image: Image.Image, prompt: str, tmpdir: Path | None
) -> tuple[list[dict[str, Any]], str | None]:
    content = _image_content(image, tmpdir)
    messages = [
        {"role": "user", "content": [content, {"type": "text", "text": prompt}]}
    ]
    return messages, content.get("url")


# ------------------------------------------------------------------- inference
def _deadline_criteria(seconds: int, device: Any = "cpu") -> tuple[Any, Any]:
    """Stop generation once *seconds* have elapsed.

    Checked between tokens, which is the only place a running ``generate`` call
    can be interrupted. Without this a pathological page could pin a core until
    ``max_new_tokens`` is exhausted.
    """
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _Deadline(StoppingCriteria):
        def __init__(self, limit: float) -> None:
            self.expires_at = time.monotonic() + limit
            self.fired = False

        def __call__(self, input_ids, scores, **kwargs: Any) -> Any:  # noqa: ANN001
            if time.monotonic() >= self.expires_at:
                self.fired = True
            # Return a per-sequence tensor: transformers 4.4x+ expects that
            # shape, and a bare bool is rejected on newer releases. It must sit
            # on the same device as input_ids or generate() raises on a
            # cpu/cuda mismatch.
            return torch.full(
                (input_ids.shape[0],),
                self.fired,
                dtype=torch.bool,
                device=input_ids.device,
            )

    criterion = _Deadline(seconds)
    return StoppingCriteriaList([criterion]), criterion


def _decode(processor: Any, token_ids) -> str:  # noqa: ANN001
    if hasattr(processor, "decode"):
        return processor.decode(token_ids, skip_special_tokens=True)
    return processor.tokenizer.decode(token_ids, skip_special_tokens=True)


def run_ocr(
    image: Image.Image,
    prompt: str,
    *,
    max_new_tokens: int | None = None,
    settings: Settings | None = None,
    manager: ModelManager | None = None,
) -> OcrResult:
    """Run one OCR pass. Blocking and CPU-bound — call from a worker thread."""
    global _use_tempfile_images

    import torch

    settings = settings or get_settings()
    manager = manager or model_manager
    bundle = manager.bundle
    limit = max_new_tokens or settings.max_new_tokens

    temp_path: str | None = None
    started = time.perf_counter()
    try:
        for attempt in (1, 2):
            messages, temp_path = _build_messages(image, prompt, settings.temp_dir)
            try:
                inputs = bundle.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(bundle.model.device)
                break
            except (TypeError, ValueError, KeyError, AttributeError) as exc:
                if attempt == 2 or _use_tempfile_images:
                    raise OcrError(f"Could not prepare the model inputs: {exc}") from exc
                logger.warning(
                    "Processor rejected an in-memory image (%s); "
                    "falling back to temp-file inputs for the rest of this process.",
                    exc,
                )
                _use_tempfile_images = True

        # GLM-OCR's processor emits token_type_ids, which generate() does not take.
        inputs.pop("token_type_ids", None)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        stopping, deadline = _deadline_criteria(
            settings.inference_timeout_seconds, bundle.model.device
        )
        with torch.inference_mode():
            output = bundle.model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=False,
                stopping_criteria=stopping,
            )

        sequence = output[0]
        completion_ids = sequence[prompt_tokens:]
        text = _decode(bundle.processor, completion_ids).strip()
        completion_tokens = int(completion_ids.shape[0])
        elapsed = time.perf_counter() - started

        if deadline.fired:
            logger.warning(
                "Generation hit the %ds deadline after %d tokens; output is partial.",
                settings.inference_timeout_seconds,
                completion_tokens,
            )

        result = OcrResult(
            text=text,
            prompt=prompt,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            seconds=round(elapsed, 3),
            truncated=completion_tokens >= limit or deadline.fired,
            image_width=image.width,
            image_height=image.height,
        )
        logger.info(
            "OCR done: %dx%d, %d prompt + %d new tokens in %.2fs (%.2f tok/s)",
            image.width,
            image.height,
            prompt_tokens,
            completion_tokens,
            elapsed,
            result.tokens_per_second,
        )
        return result
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


# --------------------------------------------------------------- async wrapper
_gate: asyncio.Semaphore | None = None
_gate_size: int | None = None


def _inference_gate(settings: Settings) -> asyncio.Semaphore:
    """Lazily build the semaphore, since it must bind to the running loop."""
    global _gate, _gate_size
    if _gate is None or _gate_size != settings.max_concurrency:
        _gate = asyncio.Semaphore(settings.max_concurrency)
        _gate_size = settings.max_concurrency
    return _gate


def reset_inference_gate() -> None:
    """Drop the cached semaphore. Used by tests between event loops."""
    global _gate, _gate_size
    _gate, _gate_size = None, None


async def arun_ocr(
    image: Image.Image,
    prompt: str,
    *,
    max_new_tokens: int | None = None,
    settings: Settings | None = None,
) -> OcrResult:
    """Await one OCR pass without blocking the event loop."""
    settings = settings or get_settings()
    async with _inference_gate(settings):
        return await anyio.to_thread.run_sync(
            lambda: run_ocr(
                image, prompt, max_new_tokens=max_new_tokens, settings=settings
            )
        )


# A batch helper used to live here. It took a list of images, which forced the
# caller to materialise every PDF page up front - the memory problem this design
# now avoids. The API layer interleaves rendering and inference instead, one page
# at a time, so callers loop over `arun_ocr` themselves.
#
# Inference stays sequential either way: batching on CPU multiplies peak memory
# without buying throughput, because one pass already uses every core.
