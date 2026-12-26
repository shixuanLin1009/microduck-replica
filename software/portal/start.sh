#!/usr/bin/env bash
# Start the menu. uv only supplies a recent enough Python; nothing else is installed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin"
command -v uv >/dev/null || { echo "uv is missing: https://docs.astral.sh/uv/" >&2; exit 1; }
exec uv run --no-project --python ">=3.11" python -I portal.py "$@"
