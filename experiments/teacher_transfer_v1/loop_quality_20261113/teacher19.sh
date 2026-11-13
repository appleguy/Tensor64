#!/bin/bash
# Manual live lease confirmation is mandatory; no waiter, never auto-admit.
set -euo pipefail
[[ $# == 3 && $3 == --lease-confirmed ]] || { echo 'usage: teacher19.sh GPU(0|1) ARM(sqqwen|sqnemo) --lease-confirmed' >&2; exit 2; }
gpu=$1; arm=$2
[[ $gpu == 0 || $gpu == 1 ]] && [[ $arm == sqqwen || $arm == sqnemo ]] || { echo invalid-argument >&2; exit 2; }
E=/srv/wrx-windows/E/Tensor64/b-vi34-sft
T=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume
TOK=/srv/wrx-windows/E/Tensor64/g2b-prod-frozen
PY=/home/tech/t64-venv/bin/python
Q=$T/seeds/quality-queue-19
MANIFEST=$Q/teacher19.manifest
EXPECTED_SELF=efc912c90098b707a1dd43e10909efae3d57a7848d2c5e8f9d0e552074b6140e
EXPECTED_MANIFEST=71a7fdeec393ce982f2c1dcba2488f05b3884bc676774ee5071e1a119fee04e5
cd "$T"
mkdir -p "$Q/attempts"
attempt=$(mktemp -d "$Q/attempts/${arm}19.gpu${gpu}.XXXXXXXX")
printf 'RUNNING\n' > "$attempt/status"
locked=0
finish() { rc=$?; trap - EXIT; if (( rc != 0 )); then printf 'ERROR rc=%s\n' "$rc" > "$attempt/status"; fi; if (( locked )); then rmdir "$Q/gpu${gpu}.lock" || true; fi; exit "$rc"; }
trap finish EXIT
exec 3>>"$attempt/receipt.log"
BASH_XTRACEFD=3; set -x
printf 'arm=%s gpu=%s lease=operator-confirmed\n' "$arm" "$gpu" >&3
sha256sum "$0" "$MANIFEST" >&3
[[ $(sed '/^EXPECTED_SELF=/d' "$0" | sha256sum | cut -d' ' -f1) == "$EXPECTED_SELF" ]] || { echo recipe-drift >&2; exit 1; }
[[ $(sha256sum "$MANIFEST" | cut -d' ' -f1) == "$EXPECTED_MANIFEST" ]] || { echo manifest-drift >&2; exit 1; }
sha256sum --check "$MANIFEST" >&3 || { echo input-drift >&2; exit 1; }
for a in sqce sqmix; do for s in 15 16 17 18; do [[ -f seeds/$a$s.loopdone && -f seeds/loop-$a$s/summary.json && -f seeds/loop-$a$s/generations.jsonl ]] && [[ $(wc -l < "seeds/loop-$a$s/generations.jsonl" | tr -d "[:space:]") == 400 ]] || { echo "prior pair $a$s incomplete" >&2; exit 1; }; done; done
[[ $(df -Pk . | awk 'NR==2{print $4}') -ge 40000000 ]] || { echo 'space below 40GB' >&2; exit 1; }
mkdir "$Q/gpu${gpu}.lock" || { echo gpu-claim-exists >&2; exit 1; }; locked=1
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) || { echo gpu-query-failed >&2; exit 1; }
[[ $uuid =~ ^GPU-[0-9a-fA-F-]+$ ]] || { echo gpu-uuid-invalid >&2; exit 1; }
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo gpu-process-query-failed >&2; exit 1; }
if grep -Fxq "$uuid" <<< "$apps"; then echo gpu-occupied >&2; exit 1; fi
item=${arm}19
for path in "out-$item" "out-$item.log" "exp-$item" "exp-$item.log" "seeds/loop-$item" "seeds/$item.loopdone" "seeds/panel-${item}g" "seeds/panel-${item}t75" "seeds/${item}g.log" "seeds/${item}t75.log" "seeds/loop-$item.log"; do [[ ! -e $path ]] || { echo "collision $path" >&2; exit 1; }; done
mkdir "seeds/claim-$item" || { echo item-claim-exists >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$E/code PYTHONDONTWRITEBYTECODE=1
rec=$E/sq-${arm#sq}.jsonl
base=d2c5f28b36aac9baace74e9ffd6e8d3e099585b895ad59031da2966c5331d444
"$PY" "$E/code/experiments/g2b_sft_design/sft_open.py" --base "$E/out-C1/final.pt" --base-sha "$base" --tokenizer "$TOK/tokenizer.json" --batch 32 --micro 16 --device cuda:0 --compile --records "$rec" --extra-records "$E/s4_replay3k.jsonl" --seed 19 --out "out-$item" --epochs 1 --lr 5e-5 --warmup 8 > "out-$item.log" 2>&1
sha=$(sha256sum "out-$item/final.pt" | cut -d' ' -f1); echo "$sha" > "out-$item/final.sha"
CUDA_VISIBLE_DEVICES= "$PY" -m experiments.g2b_sft_design.export_g3_checkpoint --checkpoint "out-$item/final.pt" --checkpoint-sha "$sha" --architecture "$TOK/architecture.json" --tokenizer "$TOK/tokenizer.json" --tokenizer-sha 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c --out "exp-$item" > "exp-$item.log" 2>&1
panel=("$PY" sft_panel_x.py --tokenizer "$TOK/tokenizer.json" --records "$E/admitted.jsonl" --chunk 6 --ckpt "out-$item/final.pt" --export "exp-$item")
"${panel[@]}" --sampler t75 --out "seeds/panel-${item}t75" > "seeds/${item}t75.log" 2>&1
"${panel[@]}" --sampler greedy --out "seeds/panel-${item}g" > "seeds/${item}g.log" 2>&1
"${panel[@]}" --sampler greedy --only-extra --extra-questions loop_eval_questions.jsonl --chunk 4 --out "seeds/loop-$item" > "seeds/loop-$item.log" 2>&1
[[ -f seeds/panel-${item}t75/summary.json && -f seeds/panel-${item}g/summary.json && -f seeds/loop-$item/summary.json && $(wc -l < "seeds/loop-$item/generations.jsonl" | tr -d "[:space:]") == 400 ]] || { echo 'incomplete output' >&2; exit 1; }
touch "seeds/$item.loopdone"
printf "SUCCESS\n" > "$attempt/status"
