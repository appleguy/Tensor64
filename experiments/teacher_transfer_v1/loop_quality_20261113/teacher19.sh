#!/bin/bash
# One teacher arm; invoke only after live lease/admission checks. No waiter.
set -euo pipefail
[[ $# == 2 ]] || { echo 'usage: teacher19.sh GPU(0|1) ARM(sqqwen|sqnemo)' >&2; exit 2; }
gpu=$1; arm=$2
[[ $gpu == 0 || $gpu == 1 ]] && [[ $arm == sqqwen || $arm == sqnemo ]] || exit 2
E=/srv/wrx-windows/E/Tensor64/b-vi34-sft
T=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume
TOK=/srv/wrx-windows/E/Tensor64/g2b-prod-frozen
PY=/home/tech/t64-venv/bin/python
cd "$T"
for a in sqce sqmix; do for s in 15 16 17 18; do [[ -f seeds/$a$s.loopdone ]] || { echo "prior pair $a$s incomplete" >&2; exit 1; }; done; done
[[ $(df -Pk . | awk 'NR==2{print $4}') -ge 40000000 ]] || { echo 'space below 40GB' >&2; exit 1; }
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then echo 'GPU occupied' >&2; exit 1; fi
item=${arm}19
for path in "out-$item" "out-$item.log" "exp-$item" "exp-$item.log" "seeds/loop-$item" "seeds/$item.loopdone" "seeds/panel-${item}g" "seeds/panel-${item}t75" "seeds/${item}g.log" "seeds/${item}t75.log" "seeds/loop-$item.log"; do [[ ! -e $path ]] || { echo "collision $path" >&2; exit 1; }; done
mkdir "seeds/claim-$item" || { echo 'claim exists' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$E/code PYTHONDONTWRITEBYTECODE=1
rec=$E/sq-${arm#sq}.jsonl
base=$(cat "$E/out-C1/final.sha")
"$PY" "$E/code/experiments/g2b_sft_design/sft_open.py" --base "$E/out-C1/final.pt" --base-sha "$base" --tokenizer "$TOK/tokenizer.json" --batch 32 --micro 16 --device cuda:0 --compile --records "$rec" --extra-records "$E/s4_replay3k.jsonl" --seed 19 --out "out-$item" --epochs 1 --lr 5e-5 --warmup 8 > "out-$item.log" 2>&1
sha=$(sha256sum "out-$item/final.pt" | cut -d' ' -f1); echo "$sha" > "out-$item/final.sha"
CUDA_VISIBLE_DEVICES= "$PY" -m experiments.g2b_sft_design.export_g3_checkpoint --checkpoint "out-$item/final.pt" --checkpoint-sha "$sha" --architecture "$TOK/architecture.json" --tokenizer "$TOK/tokenizer.json" --tokenizer-sha 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c --out "exp-$item" > "exp-$item.log" 2>&1
panel=("$PY" sft_panel_x.py --tokenizer "$TOK/tokenizer.json" --records "$E/admitted.jsonl" --chunk 6 --ckpt "out-$item/final.pt" --export "exp-$item")
"${panel[@]}" --sampler t75 --out "seeds/panel-${item}t75" > "seeds/${item}t75.log" 2>&1
"${panel[@]}" --sampler greedy --out "seeds/panel-${item}g" > "seeds/${item}g.log" 2>&1
"${panel[@]}" --sampler greedy --only-extra --extra-questions loop_eval_questions.jsonl --chunk 4 --out "seeds/loop-$item" > "seeds/loop-$item.log" 2>&1
[[ -f seeds/panel-${item}t75/summary.json && -f seeds/panel-${item}g/summary.json && -f seeds/loop-$item/summary.json && $(wc -l < "seeds/loop-$item/generations.jsonl") == 400 ]] || { echo 'incomplete output' >&2; exit 1; }
touch "seeds/$item.loopdone"
