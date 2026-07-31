#!/usr/bin/env bash
# Start the GLM-OCR API on a Linux host.
#
# Host and port come from .env / config/settings.json, so this takes no
# networking arguments - change the config, not the command line.
#
#   ./scripts/run_api.sh
#   ./scripts/run_api.sh --reload    # development only
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

VENV_PY="$PROJECT_ROOT/venv/bin/python"
[[ -x "$VENV_PY" ]] || { echo "No venv found. Run ./scripts/install.sh first." >&2; exit 1; }
[[ -f "$PROJECT_ROOT/.env" ]] || echo "No .env found - falling back to config/settings.json defaults."

# Read the binding back out of the settings layer so the banner cannot drift
# from what the service actually binds to.
BINDING="$("$VENV_PY" -c 'from app.core.config import get_settings; s = get_settings(); print(f"{s.host}:{s.port}")')"

echo "GLM-OCR API on http://$BINDING"
echo "  docs   http://$BINDING/docs"
echo "  health http://$BINDING/health"
echo "Ctrl+C to stop."
echo

if [[ "${1:-}" == "--reload" ]]; then
  # The reloader respawns the process, which reloads the weights every time.
  # Never use this in production.
  exec "$VENV_PY" -m uvicorn app.main:app \
    --host "${BINDING%:*}" --port "${BINDING##*:}" --reload
else
  exec "$VENV_PY" -m app.main
fi
