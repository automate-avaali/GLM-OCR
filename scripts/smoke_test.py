"""Load GLM-OCR and OCR one image, bypassing HTTP entirely.

Use this to separate "the model works on this box" from "the API works". Run it
before starting the service for the first time on a new machine.

    python scripts/smoke_test.py                      # generated test page
    python scripts/smoke_test.py samples/invoice.png
    python scripts/smoke_test.py page.png --task table
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.models.loader import model_manager  # noqa: E402
from app.services.ocr_service import TASK_PROMPTS, build_prompt, run_ocr  # noqa: E402
from app.utils.images import decode_image  # noqa: E402

SYNTHETIC_LINES = [
    "GLM-OCR SMOKE TEST",
    "",
    "Invoice No: INV-2026-0042",
    "Date: 30 July 2026",
    "Vendor: Avaali Solutions",
    "",
    "Description          Qty     Amount",
    "Annual licence         1    1,20,000",
    "Onboarding             1      35,000",
    "",
    "Total                       1,55,000",
]


def synthetic_page() -> Image.Image:
    """A plain rendered page, so the test needs no sample file to exist."""
    image = Image.new("RGB", (1000, 620), "white")
    draw = ImageDraw.Draw(image)
    y = 50
    for line in SYNTHETIC_LINES:
        draw.text((60, y), line, fill="black")
        y += 45
    return image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image", nargs="?", default=None, help="Image file. Omit to use a generated page."
    )
    parser.add_argument("--task", default="text", choices=[*TASK_PROMPTS, "extract"])
    parser.add_argument(
        "--schema",
        default='{"invoice_no": "", "date": "", "vendor": "", "total": ""}',
        help="JSON skeleton, used only with --task extract.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()

    settings = get_settings()
    settings.ensure_directories()
    setup_logging(settings)

    print("=" * 68)
    print("GLM-OCR smoke test")
    print("=" * 68)
    print(f"Model path : {settings.model_path}")
    print(f"Local dir  : {settings.model_is_local}")
    print(f"Device     : {settings.device} (configured)")
    print(f"dtype      : {settings.torch_dtype} (configured)")
    print()

    if args.image:
        path = Path(args.image)
        if not path.is_file():
            print(f"No such file: {path}", file=sys.stderr)
            return 2
        image = decode_image(path.read_bytes(), max_side=settings.max_image_side)
        print(f"Input      : {path} ({image.width}x{image.height})")
    else:
        image = synthetic_page()
        print(f"Input      : generated page ({image.width}x{image.height})")

    print("\nLoading weights...")
    load_started = time.perf_counter()
    try:
        model_manager.load()
    except Exception as exc:  # noqa: BLE001
        print(f"\nLoad failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "\nIf this is a missing-model error, run:\n"
            "    python scripts/download_model.py",
            file=sys.stderr,
        )
        return 1
    print(f"Loaded in {time.perf_counter() - load_started:.1f}s")

    info = model_manager.info()
    print(f"Class      : {info['model_class']}")
    print(f"Parameters : {info['parameters_millions']}M")
    print(f"Resolved   : {info['dtype']} on {info['device']}")

    # The authoritative check that the GPU is actually being used. An empty
    # accelerator block means CPU, however the config reads.
    accelerator = info.get("accelerator") or {}
    if accelerator:
        print(
            f"GPU        : {accelerator['name']}, "
            f"{accelerator['total_memory_gb']} GiB, "
            f"sm_{accelerator['compute_capability'].replace('.', '')}, "
            f"CUDA {accelerator['cuda_version']}"
        )
    else:
        print(f"Threads    : {info['torch_threads']} (CPU - no GPU in use)")

    prompt = build_prompt(args.task, schema=args.schema if args.task == "extract" else None)
    print(f"\nPrompt     : {prompt.splitlines()[0]}")
    print("Running inference...\n")

    result = run_ocr(image, prompt, max_new_tokens=args.max_new_tokens)

    print("-" * 68)
    print(result.text or "(the model returned nothing)")
    print("-" * 68)
    print(
        f"{result.completion_tokens} tokens in {result.seconds:.1f}s "
        f"({result.tokens_per_second} tok/s), prompt was {result.prompt_tokens} tokens"
    )
    if result.truncated:
        print("NOTE: output was cut off — raise --max-new-tokens.")

    print("\nSmoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
