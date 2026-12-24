#!/usr/bin/env bash
# Keep the workbench running in the background, also after a restart of the PC, and let your
# other Tailscale devices open it. Undo: ./install-service.sh --remove
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unit=microduck-workbench.service
file="$HOME/.config/systemd/user/$unit"

if [ "${1:-}" = --remove ]; then
  systemctl --user disable --now "$unit" || true
  rm -f "$file"
  systemctl --user daemon-reload
  tailscale serve --tcp=80 off || true
  exit 0
fi

mkdir -p "$(dirname "$file")"
cat > "$file" <<EOF
[Unit]
Description=MicroDuck workbench

[Service]
ExecStart="$here/start.sh"
Restart=on-failure
RestartSec=5
TimeoutStartSec=infinity

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable "$unit"
systemctl --user restart "$unit"
loginctl enable-linger || echo "Without lingering the workbench only runs while you are logged in." >&2

# Only forwards connections that arrive over Tailscale; the workbench itself stays on 127.0.0.1.
tailscale serve --bg --tcp=80 tcp://localhost:8200
echo "Open http://$(tailscale ip -4)/ on any of your Tailscale devices."
