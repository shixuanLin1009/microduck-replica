#!/usr/bin/env bash
# Install what is missing, build the page when its source changed, then start the workbench.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin"

command -v uv >/dev/null || { echo "uv is missing: https://docs.astral.sh/uv/" >&2; exit 1; }

page=frontend/dist/index.html
if [ ! -f "$page" ] || [ -n "$(find frontend/src frontend/index.html frontend/package-lock.json -newer "$page" -print -quit)" ]; then
  if command -v npm >/dev/null; then
    (cd frontend && npm ci && npm run build)
  elif [ -f "$page" ]; then
    echo "npm is missing, so the page was not rebuilt; starting with the older one." >&2
  else
    echo "npm is missing (Node.js 22 or newer is needed to build the page)." >&2
    exit 1
  fi
fi

# A ROS setup puts its own packages on PYTHONPATH, which must not reach this environment.
unset PYTHONPATH
exec uv run --project backend --frozen --no-dev workbench "$@"
