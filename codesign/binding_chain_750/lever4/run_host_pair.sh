#!/bin/bash
set -eo pipefail
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
base=$PWD/codesign/binding_chain_750/lever4
expected=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt
bank=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1/sol11_bank.bin
modes=(off on)
if [[ "${1:-}" == "--on-only" ]]; then modes=(on); fi
for mode in "${modes[@]}"; do
  echo "HOST START $mode $(date +%T)" >&2
  (
    cd "$base/rom-$mode/g5l2"
    T64_G3_ASSETS="$PWD/build/obj/fsroot" ./build/host_engram_replay_f704_g5r2 \
      oracle/weights_full.bin oracle/prompts.bin engram_kv_fused.bin engram_norms.bin \
      "$bank" oracle/moe_experts.bin
  ) > "$base/host-$mode-t75.txt" 2> "$base/host-$mode.err"
  cmp "$expected" "$base/host-$mode-t75.txt"
  echo "HOST PASS $mode $(wc -l < "$base/host-$mode-t75.txt") T75 lines; SHA $(shasum -a 256 "$base/host-$mode-t75.txt" | cut -c1-16)" >&2
done
