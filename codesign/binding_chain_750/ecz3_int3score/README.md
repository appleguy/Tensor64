# D640 INT3-clipped hot-tensor score

`hot_tensors.json` pins the 47 greedy census matrices (7aa1a866), D640 checkpoint/export/architecture identities, signed code range `[-4,3]`, and unchanged Q0.15 scales. `clip_export.py` produces the clipped INT4-code export under ignored `work/clipped-export/`; it never edits the source export. The 1,505,280 B/token INT3 packing estimate is prospective, not a packed export.

## CPU scoring

Use the existing CPU venv and wait for idle local CPU before running. The review wrapper points at absent `cond_gap_nll_b.py`/M5Max venv on this host; use the tracked equivalent `experiments/g2b_sft_design/cond_gap/cond_gap_nll.py` to generate the same rows consumed by `review_pack.nll_table`.

```sh
cd /Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-ecz3-int3score
W="$PWD"; H="$W/codesign/binding_chain_750/ecz3_int3score"; P=/Volumes/NVM/Tensor64-Private/working/b-ecz4
PY=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python
$PY "$H/clip_export.py"
$PY experiments/g2b_sft_design/retro_run/review/review_pack.py sets \
  --heldout200 /Volumes/NVM/Tensor64-Private/results/b-913l3-cond-gap/heldout200.jsonl \
  --panel391 /Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1/panel391.jsonl \
  --out "$H/work/scores/sets"
$PY -m experiments.g2b_sft_design.cond_gap.cond_gap_nll \
  --ckpt "$P/in/ckpt_step_17172.pt" --export "$P/export" \
  --tokenizer /Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json \
  --heldout "$H/work/scores/sets/panel391_ids.jsonl" --train "$H/work/scores/sets/fixed95.jsonl" \
  --out "$H/work/scores/int4" --threads 1 --batch 24 --device cpu
$PY "$H/score_int3_clipped.py" --ckpt "$P/in/ckpt_step_17172.pt" \
  --export "$H/work/clipped-export" \
  --tokenizer /Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json \
  --heldout "$H/work/scores/sets/panel391_ids.jsonl" --train "$H/work/scores/sets/fixed95.jsonl" \
  --out "$H/work/scores/clipped" --threads 1 --batch 24 --device cpu
$PY "$H/report_review_bpb.py" --int4-score "$H/work/scores/int4" \
  --clipped-score "$H/work/scores/clipped"
```

`report_review_bpb.py` calls the actual review-pack `nll_table`, reports heldout200 and fixed95 BPB and percent changes, and applies the lead's heldout200 `<=1.0%` adoption gate. Keep `work/` local; it is ignored by Git and all generated paths are under this worktree.

## Byte-exact sampler regeneration (after adoption)

Use the established D640 host-only build recipe (`/Volumes/NVM/Tensor64-Private/working/b-ecz4/RUN.md`), redirect its output root into this worktree, and replace only `--trained-export` with `"$H/work/clipped-export"`. Keep the pinned checkpoint, prompt, architecture, bank extents, and flags unchanged; no console or card operation is part of this recipe:

```sh
cd /Volumes/NVM/AI_Coding_Projects/.lane-worktrees/Tensor64/t64-ecz3-int3score
W="$PWD"; H="$W/codesign/binding_chain_750/ecz3_int3score"; P=/Volumes/NVM/Tensor64-Private/working/b-ecz4
python3 scripts/build_g3_stream_decoder_v1.py --output-root "$H/work/sampler-build" --ctx 256 --text-pad 4096 \
  --prompts "$P/prompt.json" --trained-export "$H/work/clipped-export" \
  --trained-checkpoint "$P/in/ckpt_step_17172.pt" \
  --g3-architecture /Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/architecture.json \
  --g3-sustained --g3-physical --g3-t75 --g3-ring-regions --g3-stack-paint --g3-rows-on-sd \
  --g3-sd-rows-lba 8410000 --g3-sd-extents "$P/bank_extents_8500000.json" \
  --g3-expert-slots 2 --g3-ffn-expert-overlap --g3-tile-epilogue --g3-ffn-tile \
  --g3-attention-pipeline --g3-attn-align1024 --g3-rsp-attention-sched \
  --g3-input-cache --g3-input-priority --g3-no-trace-buffer --moe-gap 4:5236800
```

The build creates no card write; it only assembles local files in `work/`. The current build's manifest identifies the CPU replay executable and inputs:

```sh
BUILD="$H/work/sampler-build/g5l2"; OUT="$H/work/sampler-reference"
mkdir -p "$OUT"
"$BUILD/build/host_engram_replay_f576_g5r2" \
  "$BUILD/oracle/weights_full.bin" "$BUILD/oracle/prompts.bin" \
  "$BUILD/engram_kv_fused.bin" "$BUILD/engram_norms.bin" \
  "$H/work/clipped-export/sol11_bank.bin" "$BUILD/oracle/moe_experts.bin" \
  > "$OUT/expected-t75.txt"
shasum -a 256 "$OUT/expected-t75.txt"
# Repeat the replay into a temporary file; cmp must succeed for byte-exact determinism.
"$BUILD/build/host_engram_replay_f576_g5r2" \
  "$BUILD/oracle/weights_full.bin" "$BUILD/oracle/prompts.bin" \
  "$BUILD/engram_kv_fused.bin" "$BUILD/engram_norms.bin" \
  "$H/work/clipped-export/sol11_bank.bin" "$BUILD/oracle/moe_experts.bin" \
  > "$OUT/expected-t75.repeat.txt"
cmp "$OUT/expected-t75.txt" "$OUT/expected-t75.repeat.txt"
```

The established build invocation is in the b-ecz4 run sheet; retain its exact D640 flags/inputs and set `--output-root "$H/work/sampler-build"`. Replay stdout is the 128-row T75 sampler byte stream; preserve this file and SHA for the later INT3-packed build comparison. The 47 tensor names and byte offsets/scales are recorded in `hot_tensors.json` and the clipped export manifest.
