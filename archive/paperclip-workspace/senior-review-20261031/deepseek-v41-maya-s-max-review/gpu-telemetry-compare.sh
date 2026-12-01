#!/bin/zsh
set -u
while true; do
  printf '\033[H\033[2J'
  echo 'DEEPSEEK V4.1 MAYA-S | 1x RTX4090 / 3x GPU'
  date '+%Y-%m-%d %H:%M:%S PDT'
  echo 'MAX reasoning | 96K | MTP2 | 8GiB Engram row cache'
  echo 'P: Engram disk, CPU experts RAM (bounded 160GB)'
  echo '--------------------------------------------------'
  ssh -oBatchMode=yes -oConnectTimeout=3 WRX80 'powershell -NoProfile -NonInteractive -File F:\z-tmp\glm-engine-comparison-20261030\gpu4090-vs-three-deepseek-20261031\live-compare.ps1' 2>&1 | head -c 2800
  echo
  echo 'Read-only telemetry. No Maya dashboard.'
  sleep 7
done
