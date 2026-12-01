#!/bin/zsh
set -u
while true; do
  printf '\033[H\033[2J'
  echo 'DEEPSEEK V4.1 MAYA-S | RTX 3090 | LIVE'
  date '+%Y-%m-%d %H:%M:%S'
  echo 'MAX reasoning budget100 / 96K / Engram SSD'
  echo 'Maya dashboard disabled'
  echo '--------------------------------------'
  ssh -oBatchMode=yes -oConnectTimeout=4 WRX80 'powershell -NoProfile -NonInteractive -File F:\z-tmp\glm-engine-comparison-20261030\deepseek_live_telemetry.ps1' 2>&1|head -c 1900
  echo
  echo 'Read-only performance view'
  sleep 7
done
