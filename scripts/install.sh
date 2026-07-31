#!/usr/bin/env bash
# Create the virtual environment and install dependencies on a Linux host.
#
# The Linux counterpart of install.ps1. Idempotent - re-run after a git pull.
#
#   ./scripts/install.sh              # auto-detect GPU vs CPU
#   ./scripts/install.sh --gpu        # force the CUDA build
#   ./scripts/install.sh --cpu        # force the CPU-only build
#   ./scripts/install.sh --dev        # add pytest and ruff
#   ./scripts/install.sh --recreate   # rebuild the venv from scratch
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

MODE=auto
DEV=0
RECREATE=0
for arg in "$@"; do
  case "$arg" in
    --gpu)      MODE=gpu ;;
    --cpu)      MODE=cpu ;;
    --dev)      DEV=1 ;;
    --recreate) RECREATE=1 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

echo "Project root: $PROJECT_ROOT"

# --- Decide GPU vs CPU ------------------------------------------------------
if [[ "$MODE" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    MODE=gpu
    echo "Detected NVIDIA GPU:"
    nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader | sed 's/^/  /'
  else
    MODE=cpu
    echo "No NVIDIA GPU detected - installing the CPU build."
  fi
fi

# --- Interpreter ------------------------------------------------------------
PYTHON=""
for candidate in python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then PYTHON="$candidate"; break; fi
done
[[ -n "$PYTHON" ]] || { echo "No python3 found. Install python3 and python3-venv." >&2; exit 1; }
echo "Interpreter : $($PYTHON --version) at $(command -v $PYTHON)"

# --- Virtual environment ----------------------------------------------------
VENV="$PROJECT_ROOT/venv"
if [[ "$RECREATE" == "1" && -d "$VENV" ]]; then
  echo "Removing the existing venv..."
  rm -rf "$VENV"
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Creating venv..."
  "$PYTHON" -m venv "$VENV"
else
  echo "Reusing the existing venv."
fi
VENV_PY="$VENV/bin/python"

# --- Dependencies -----------------------------------------------------------
echo
echo "Upgrading pip, setuptools, wheel..."
"$VENV_PY" -m pip install --upgrade pip setuptools wheel

if [[ "$MODE" == "gpu" ]]; then REQ="requirements/linux-gpu.txt"; else REQ="requirements/base.txt"; fi
if [[ "$DEV" == "1" ]]; then
  echo
  echo "Installing $REQ plus dev tools..."
  "$VENV_PY" -m pip install -r "$REQ" pytest pytest-asyncio httpx ruff
else
  echo
  echo "Installing $REQ (torch is a large download on GPU - allow several minutes)..."
  "$VENV_PY" -m pip install -r "$REQ"
fi

# The CPU profile has no torch line of its own; base.txt deliberately omits it.
if [[ "$MODE" == "cpu" ]]; then
  echo "Installing CPU-only torch..."
  "$VENV_PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

# --- Local configuration ----------------------------------------------------
if [[ ! -f "$PROJECT_ROOT/.env" ]]; then
  cp "$PROJECT_ROOT/.env.example" "$PROJECT_ROOT/.env"
  echo
  echo "Created .env from .env.example - edit GLMOCR_MODEL_PATH before starting."
else
  echo
  echo ".env already exists; leaving it untouched."
fi
mkdir -p data/uploads data/outputs data/temp logs

# --- Report -----------------------------------------------------------------
echo
echo "Installed versions:"
"$VENV_PY" - <<'PY'
import platform, torch, transformers, fastapi
print(f"  python       {platform.python_version()}")
print(f"  torch        {torch.__version__}")
print(f"  transformers {transformers.__version__}")
print(f"  fastapi      {fastapi.__version__}")
print(f"  cuda build   {torch.version.cuda}")
print(f"  cuda usable  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  gpu          {p.name}, {p.total_memory / 1024**3:.1f} GiB, sm_{p.major}{p.minor}")
else:
    print(f"  threads      {torch.get_num_threads()}")
PY

echo
echo "Install complete."
echo "Next:"
echo "  1. edit .env  (GLMOCR_MODEL_PATH, GLMOCR_API_KEYS, GLMOCR_DEVICE)"
echo "  2. ./venv/bin/python scripts/download_model.py"
echo "  3. ./venv/bin/python scripts/smoke_test.py"
echo "  4. ./scripts/run_api.sh"
