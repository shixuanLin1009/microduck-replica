#!/usr/bin/env bash
# Keep the workbench running in the background, also after a restart of the PC, and let your
# other Tailscale devices open it. Remove: ./install-service.sh --remove (lingering stays on; see README).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
unit=microduck-workbench.service
file="$HOME/.config/systemd/user/$unit"

if [ "${1:-}" = --remove ]; then
  systemctl --user disable --now "$unit" || true
  rm -f "$file"
  systemctl --user daemon-reload
  exit 0
fi

mkdir -p "$(dirname "$file")"
cat > "$file" <<EOF
[Unit]
Description=MicroDuck workbench

[Service]
# Tailscale may connect a little later than this service starts.
ExecStartPre=/usr/bin/timeout 300 /bin/sh -c "until tailscale ip -4; do sleep 3; done"
ExecStart="$here/start.sh" --tailscale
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

echo "Open http://$(tailscale ip -4):8200/ on any of your Tailscale devices, once it has started."
