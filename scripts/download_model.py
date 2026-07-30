"""Download the GLM-OCR weights to a directory outside the repo.

Keeping weights out of the application folder means a model upgrade is a config
change, not a code change, and `git pull` never has to reason about 2 GB files.

    python scripts/download_model.py
    python scripts/download_model.py --target D:/AI/Models/GLM-OCR
    python scripts/download_model.py --revision <commit-sha>   # pin exactly

Re-running is cheap: already-present files are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make `app` importable when run as `python scripts/download_model.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402

DEFAULT_REPO = "zai-org/GLM-OCR"


def human(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def directory_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> int:
    settings = get_settings()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo", default=DEFAULT_REPO, help=f"Hugging Face repo id (default: {DEFAULT_REPO})"
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Destination directory. Defaults to GLMOCR_MODEL_PATH from .env.",
    )
    parser.add_argument(
        "--revision",
        default=settings.model_revision,
        help="Branch, tag or commit sha. Pin a sha in production.",
    )
    parser.add_argument(
        "--token", default=None, help="HF token, only needed for gated repos."
    )
    args = parser.parse_args()

    target_raw = args.target or settings.model_path
    if "/" in target_raw and not Path(target_raw).is_absolute() and target_raw.count("/") == 1:
        # GLMOCR_MODEL_PATH is still the repo id, so no destination was chosen.
        print(
            f"GLMOCR_MODEL_PATH is still the repo id ({target_raw!r}).\n"
            "Pass --target, or set GLMOCR_MODEL_PATH to a directory in .env, e.g.\n"
            "    GLMOCR_MODEL_PATH=D:/AI/Models/GLM-OCR",
            file=sys.stderr,
        )
        return 2

    target = Path(target_raw).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "huggingface_hub is missing. Install dependencies first:\n"
            "    pip install -r requirements/windows-cpu.txt",
            file=sys.stderr,
        )
        return 1

    print(f"Repo     : {args.repo}")
    print(f"Revision : {args.revision}")
    print(f"Target   : {target}")
    print("Downloading (roughly 2 GB; resumes if interrupted)...\n")

    started = time.perf_counter()
    try:
        snapshot_download(
            repo_id=args.repo,
            revision=args.revision,
            local_dir=str(target),
            token=args.token,
            # Skip formats we never load; the safetensors weights are enough.
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.gguf"],
        )
    except Exception as exc:  # noqa: BLE001 - hub raises many types
        print(f"\nDownload failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - started
    print(f"\nDone in {elapsed:.0f}s — {human(directory_size(target))} on disk.")
    print("\nNow set this in your .env:")
    print(f"    GLMOCR_MODEL_PATH={target.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
