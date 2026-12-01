#!/bin/zsh
set -u
while true; do
  printf '\033[H\033[2J'
  echo "MAYA-L / WRX80 RTX 3090"
  date '+%Y-%m-%d %H:%M:%S %Z'
  echo "96K context • draft 2 • performance"
  echo "------------------------------------"
  ssh -oBatchMode=yes -oConnectTimeout=3 WRX80 'powershell -NoProfile -NonInteractive -File F:\z-tmp\glm-engine-comparison-20261030\paperclip-maya-l-96k\live-telemetry.ps1' 2>&1 | head -c 3500
  echo
  echo "Last prefill may be prefix-warm."
  echo "OpenCode receipts verify cached tokens."
  echo "Viewer only. No inference requests."
  sleep 8
done
