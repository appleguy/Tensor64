#!/bin/bash
# Run from installed binaries and immutable private inputs, not the removable lane worktree.
set -euo pipefail
runtime=/Volumes/NVM/AI_Agent_Runtime/tmp/t-qa-panel
base=/Volumes/NVM/Tensor64-Private/working/qa-pilot/panel-v1
requests=$base/prepared-v2/requests.jsonl
lockbox=/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v2/lockbox.jsonl
out=/Volumes/NVM/Tensor64-Private/working/tokenizer_control_v1/correctness_panel
trap 'rc=$?; if (( rc != 0 )); then printf "pipeline exited %s; see panel.log\n" "$rc" > "$runtime/panel.failed"; fi' EXIT
# A fresh version preserves interrupted intents; only complete, bound receipts are reused.
mkdir -p "$base/sabi-w680-v2/units"
for d in "$base"/sabi-w680-v1/units/*; do
  if [[ -f "$d/receipt.json" ]]; then cp -nR "$d" "$base/sabi-w680-v2/units/"; fi
done
"$runtime/qa-panel-collect-v6" --requests "$requests" --run-root "$base/sabi-w680-v2" --lockbox "$lockbox" --persona "$runtime/PERSONA.md" --out "$base/collect-v6-initial"
"$runtime/qa-panel-author-v6" --plans "$base/partitions" --requests "$requests" --template "$runtime/panel_author_prompt.md" --out-root "$base/sabi-w680-v2"
"$runtime/qa-panel-collect-v6" --requests "$requests" --run-root "$base/sabi-w680-v2" --lockbox "$lockbox" --persona "$runtime/PERSONA.md" --out "$base/collect-v6-final"
"$runtime/qa-panel-review-v6" --candidates "$base/collect-v6-final/candidates.jsonl" --out-root "$base/critic-deepseek-v6"
# Fail closed on a shortfall: never silently omit the approved extra-window pass.
"$runtime/qa-panel-freeze-v6" --candidates "$base/collect-v6-final/candidates.jsonl" --review-root "$base/critic-deepseek-v6" --lockbox "$lockbox" --requests "$requests" --author-root "$base/sabi-w680-v2" --out "$out"
printf 'panel complete\n' > "$runtime/panel.done"
