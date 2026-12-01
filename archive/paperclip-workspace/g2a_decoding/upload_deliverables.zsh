#!/bin/zsh -f
set -eu
export PAPERCLIP_HELPER_STATE_DIR=/Volumes/NVM/Paperclip/workspaces/tensor64/g2a_decoding/artifact-helper
export PAPERCLIP_API_URL="${PAPERCLIP_API_URL%/}"
export PAPERCLIP_API_URL="${PAPERCLIP_API_URL%/api}"
helper=/Volumes/NVM/Paperclip/instances/main/runs/SCO-868-1106-Codex-Sol-High-kWiUwT/skills/paperclip/scripts/paperclip-upload-artifact.sh
here=/Volumes/NVM/Paperclip/workspaces/tensor64/g2a_decoding
out=/Volumes/NVM/Tensor64-Private/g2a_decoding
bash "$helper" "$here/REPORT.md" --title 'G2-A decoding report' --summary 'HOST / UNCLEAN: 48 cells with blinded coherence, repetition, distinct-2, length, EOS, bootstrap intervals and provisional VR4300 sampler recommendation.' --output json > "$here/upload-report.json"
jq -e '.attachment.id and .workProduct.id' "$here/upload-report.json" >/dev/null
printf '%s\n' 'Report attachment and work product verified.'
bash "$helper" "$out/results.json" --title 'G2-A per-sample results' --summary 'All 960 generated continuations, frozen blind grades, per-sample metrics, 48 summary cells, residuals and methodology.' --no-primary --output json > "$here/upload-results.json"
jq -e '.attachment.id and .workProduct.id' "$here/upload-results.json" >/dev/null
printf '%s\n' 'Results attachment and work product verified.'
bash "$helper" "$out/receipt.json" --title 'G2-A provenance receipt' --summary 'Checkpoint, tokenizer, prompt, generator, analysis, blind-grade and output SHA-256 bindings, generation recovery and measured wall times.' --no-primary --output json > "$here/upload-receipt.json"
jq -e '.attachment.id and .workProduct.id' "$here/upload-receipt.json" >/dev/null
printf '%s\n' 'Receipt attachment and work product verified.'
