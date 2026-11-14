#!/bin/bash
# STAGED, NOT RUN (b-913l.4.2). Needs: (a) D640 builder support (E_D=512 is hardcoded in
# benchmarks/n64/e2e_decoder_v1/e2e_core.h; sol11_sd_bank.architecture_geometry rejects d_model!=640-class,
# num_experts!=10) and (b) the SC64 console. Usage: stage_d640_footprint_run.sh ARCH.json EXPORT CKPT PROMPT BANK_EXTENTS OUT
set -euo pipefail
arch=$1 export_dir=$2 ckpt=$3 prompt=$4 extents=$5 out=$6
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
# 1. build with stack paint on (the builder's STACK_PAINT switch; grep STACK_PAINT in the builder for the flag spelling)
python3 scripts/build_g3_stream_decoder_v1.py --output-root "$out/build" --builds g5l2 --ctx 256 --vocab 16384 \
  --engram real --text-pad 4096 --prompts "$prompt" --trained-export "$export_dir" --trained-checkpoint "$ckpt" \
  --g3-architecture "$arch" --g3-sustained --g3-physical --g3-sustained-profile --g3-t75 --g3-ring-regions \
  --g3-sd-extents "$extents"
# 2. one console run over the 256 positions (bank/verify ROM args per GATE_GUEST_RUNBOOK.md)
#    python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py --build ... --output "$out/run1" ...
# 3. partition: link map + ELF + sampled heap high-water + stack paint (T64SAMPLE,STACK observed_bytes)
python3 benchmarks/n64/g3_champ16k_runtime_v1/rdram_ledger.py "$out/build/g5l2" --physical-run "$out/run1" \
  --tool-prefix /Users/tech/.local/share/n64-toolchain/bin/mips64-elf- > "$out/ledger.json"
python3 benchmarks/n64/g3_champ16k_runtime_v1/audit_rdram_peak.py "$out/build/g5l2" --physical-run "$out/run1" --limit 7597480
