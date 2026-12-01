#!/bin/sh
# Single-host Codex RC service for Tensor64. Subprocess stays foreground;
# launchd supervises it. No credentials or tokens embedded in this file.
set -eu
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
exec /opt/homebrew/bin/codex remote-control --no-daemon --json \
  -c 'model="gpt-6.1-terra"' \
  -c 'model_reasoning_effort="medium"' \
  -c 'model_auto_compact_token_limit=200000'
