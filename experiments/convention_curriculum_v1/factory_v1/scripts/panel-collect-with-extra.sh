#!/bin/bash
# Hot-swapped at the original job's post-author collect step.
set -euo pipefail
r=/Volumes/NVM/AI_Agent_Runtime/tmp/t-qa-panel
b=/Volumes/NVM/Tensor64-Private/working/qa-pilot/panel-v1
lb=/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v2/lockbox.jsonl
req=$b/extra-v7/requests.jsonl
# The calling job has already completed the 240 original requests.
"$r/qa-panel-author-v7" --plans "$b/partitions" --requests "$req" --template "$r/panel_author_prompt.md" --out-root "$b/sabi-w680-extra-v7" --extra
"$r/qa-panel-collect-v7" --requests "$b/prepared-v2/requests.jsonl" --run-root "$b/sabi-w680-v2" --lockbox "$lb" --persona "$r/PERSONA.md" --out "$b/collect-v7-original"
"$r/qa-panel-collect-v7" --requests "$req" --run-root "$b/sabi-w680-extra-v7" --lockbox "$lb" --persona "$r/PERSONA.md" --out "$b/collect-v7-extra"
mkdir "$b/collect-v6-final"
cat "$b/collect-v7-original/candidates.jsonl" > "$b/collect-v6-final/candidates.jsonl"
/usr/bin/jq -c 'select(.category != "persona" and .category != "greeting")' "$b/collect-v7-extra/candidates.jsonl" >> "$b/collect-v6-final/candidates.jsonl"
cat "$b/collect-v7-original/drops.jsonl" "$b/collect-v7-extra/drops.jsonl" > "$b/collect-v6-final/drops.jsonl"
