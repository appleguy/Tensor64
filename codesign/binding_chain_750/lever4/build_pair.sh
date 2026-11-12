#!/bin/bash
set -eo pipefail
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
base=codesign/binding_chain_750/lever4
args=(
  --trained-export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1
  --trained-checkpoint /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/final-e1.pt
  --g3-architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json
  --ctx 256 --g3-sustained --g3-physical --g3-t75
  --g3-sd-extents /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/bank_extents.json
  --prompts /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/chat_prompt.json
  --allow-dirty --text-pad 4096 --moe-gap 4:1786048
)
modes=(off on)
if [[ "${1:-}" == "--on-only" ]]; then modes=(on); fi
if [[ "${1:-}" == "--off-only" ]]; then modes=(off); fi
for mode in "${modes[@]}"; do
  extra=()
  if [[ "$mode" == on ]]; then extra=(--g3-attention-runahead 4); fi
  if [[ -e "$base/rom-$mode" ]]; then echo "Refusing to overwrite preexisting $base/rom-$mode" >&2; exit 1; fi
  echo "START $mode $(date +%T)" >&2
  python3 scripts/build_g3_stream_decoder_v1.py "${args[@]}" "${extra[@]}" --output-root "$PWD/$base/rom-$mode" \
    > "$base/build-$mode.log" 2>&1 || { tail -45 "$base/build-$mode.log"; exit 1; }
  echo "DONE $mode $(date +%T)" >&2
  jq '{rom_sha256,dram_estimate:.rdram_estimated_bytes,depth:.g3_runtime.attention_runahead_depth}' "$base/rom-$mode/g5l2/manifest.json"
done
