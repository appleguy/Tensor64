#!/bin/zsh
# One bounded Go scan (exact, then 8-word shingle) of the decoded Q16 training mix; run only after mac-lead's explicit release.
set -e
cd /Volumes/NVM/AI_Agent_Runtime/tmp/t64-codesign/containment
mkdir -p scan_out
echo "start $(date '+%Y-%m-%d %H:%M:%S %Z')"
shasum -a 256 q16_train_text/*.jsonl | tee scan_out/train_shards.sha256
echo "--- exact"
time nice -n 10 ./contain -mode exact -w 4 -in items -out scan_out/exact.json q16_train_text/q16_train_text_*.jsonl
echo "--- shingle 8"
time nice -n 10 ./contain -mode shingle -n 8 -w 4 -in items -out scan_out/sh8.json q16_train_text/q16_train_text_*.jsonl
echo "end $(date '+%Y-%m-%d %H:%M:%S %Z')"
