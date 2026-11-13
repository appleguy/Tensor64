#!/bin/bash
# teacher19 v2: staged T-only source (no E/code), accepted --execution-record, receipt verified before export/panels/loopdone.
# Manual live lease and per-arm notification confirmation are mandatory; no waiter, never auto-admit.
set -euo pipefail
[[ $# == 4 && $3 == --lease-confirmed && $4 == --notify-verified ]] || { echo 'usage: teacher19_v2.sh GPU(0|1) ARM(sqqwen|sqnemo) --lease-confirmed --notify-verified' >&2; exit 2; }
gpu=$1; arm=$2
[[ $gpu == 0 || $gpu == 1 ]] && [[ $arm == sqqwen || $arm == sqnemo ]] || { echo invalid-argument >&2; exit 2; }
E=/srv/wrx-windows/E/Tensor64/b-vi34-sft
T=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume
S=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume/code-t19v2-e3d0a609
TOK=/srv/wrx-windows/E/Tensor64/g2b-prod-frozen
PY=/home/tech/t64-venv/bin/python
QL=$T/seeds/quality-queue-19
Q=$T/seeds/quality-queue-19-v2
MANIFEST=$Q/teacher19_v2.manifest
VER=$S/teacher19_verify_receipt.py
EXPECTED_SELF=ca9cdf1828eff2712592df3338fb03fc93d49ec270ea84bc4ac9ff20fbf77e6a
EXPECTED_MANIFEST=627c0553a3f25bcb40f54c87046617c0df243c5acf16bd6e38609cc3d3056f37
cd "$T"
mkdir -p "$Q/attempts"
attempt=$(mktemp -d "$Q/attempts/${arm}19.gpu${gpu}.XXXXXXXX")
printf 'RUNNING\n' > "$attempt/status"
locked=0
finish() { rc=$?; trap - EXIT; if (( rc != 0 )); then printf 'ERROR rc=%s\n' "$rc" > "$attempt/status"; fi; if (( locked )); then rmdir "$QL/gpu${gpu}.lock" || true; fi; exit "$rc"; }
trap finish EXIT
exec 3>>"$attempt/receipt.log"
BASH_XTRACEFD=3; set -x
printf 'arm=%s gpu=%s lease=operator-confirmed notify=operator-verified\n' "$arm" "$gpu" >&3
sha256sum "$0" "$MANIFEST" >&3
[[ $(sed '/^EXPECTED_SELF=/d' "$0" | sha256sum | cut -d' ' -f1) == "$EXPECTED_SELF" ]] || { echo recipe-drift >&2; exit 1; }
[[ $(sha256sum "$MANIFEST" | cut -d' ' -f1) == "$EXPECTED_MANIFEST" ]] || { echo manifest-drift >&2; exit 1; }
sha256sum --check "$MANIFEST" >&3 || { echo input-drift >&2; exit 1; }
"$PY" -P -s "$VER" tree --root "$S" --manifest "$MANIFEST" >&3 || { echo source-tree-drift >&2; exit 1; }
CUDA_VISIBLE_DEVICES= PYTHONPATH=$S PYTHONDONTWRITEBYTECODE=1 "$PY" -P -s "$VER" imports --root "$S" experiments.g2b_sft_design.sft_open experiments.g2b_sft_design.sft_exec_record experiments.g2b_sft_design.templates experiments.g2b_sft_design.export_g3_checkpoint experiments.t64_quality.t64cs_hybrid >&3 || { echo import-not-staged >&2; exit 1; }
for a in sqce sqmix; do for s in 15 16 17 18; do [[ -f seeds/$a$s.loopdone && -f seeds/loop-$a$s/summary.json && -f seeds/loop-$a$s/generations.jsonl ]] && [[ $(wc -l < "seeds/loop-$a$s/generations.jsonl" | tr -d "[:space:]") == 400 ]] || { echo "prior pair $a$s incomplete" >&2; exit 1; }; done; done
[[ $(df -Pk . | awk 'NR==2{print $4}') -ge 40000000 ]] || { echo 'space below 40GB' >&2; exit 1; }
mkdir "$QL/gpu${gpu}.lock" || { echo gpu-claim-exists >&2; exit 1; }; locked=1
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader) || { echo gpu-query-failed >&2; exit 1; }
[[ $uuid =~ ^GPU-[0-9a-fA-F-]+$ ]] || { echo gpu-uuid-invalid >&2; exit 1; }
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || { echo gpu-process-query-failed >&2; exit 1; }
if grep -Fxq "$uuid" <<< "$apps"; then echo gpu-occupied >&2; exit 1; fi
item=${arm}19
for path in "out-$item" "out-$item.log" "exp-$item" "exp-$item.log" "seeds/loop-$item" "seeds/$item.loopdone" "seeds/panel-${item}g" "seeds/panel-${item}t75" "seeds/${item}g.log" "seeds/${item}t75.log" "seeds/loop-$item.log"; do [[ ! -e $path ]] || { echo "collision $path" >&2; exit 1; }; done
mkdir "seeds/claim-$item" || { echo item-claim-exists >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$S PYTHONDONTWRITEBYTECODE=1
rec=$E/sq-${arm#sq}.jsonl
base=d2c5f28b36aac9baace74e9ffd6e8d3e099585b895ad59031da2966c5331d444
run=t19v2.$arm.seed19.$(basename "$attempt")
printf 'run_id=%s source_root=%s\n' "$run" "$S" >&3
"$PY" -P -s "$S/experiments/g2b_sft_design/sft_open.py" --base "$E/out-C1/final.pt" --base-sha "$base" --tokenizer "$TOK/tokenizer.json" --batch 32 --micro 16 --device cuda:0 --compile --records "$rec" --extra-records "$E/s4_replay3k.jsonl" --seed 19 --out "out-$item" --epochs 1 --lr 5e-5 --warmup 8 --execution-record --run-id "$run" > "out-$item.log" 2>&1
cfg=$(printf '{"seed":19,"epochs":1,"batch":32,"micro":16,"lr":5e-5,"warmup":8,"compile":true,"device":"cuda:0","base_sha":"%s","out":"out-%s"}' "$base" "$item")
sha=$("$PY" -P -s "$VER" receipt --out "out-$item" --run-id "$run" --root "$S" --manifest "$MANIFEST" --expect-config "$cfg" --expect-input "base=$E/out-C1/final.pt" --expect-input "tokenizer=$TOK/tokenizer.json" --expect-input "records=$rec" --expect-input "extra_records=$E/s4_replay3k.jsonl") || { echo receipt-invalid >&2; exit 1; }
[[ $sha =~ ^[0-9a-f]{64}$ ]] || { echo receipt-sha-invalid >&2; exit 1; }
echo "$sha" > "out-$item/final.sha"
CUDA_VISIBLE_DEVICES= "$PY" -P -s -m experiments.g2b_sft_design.export_g3_checkpoint --checkpoint "out-$item/final.pt" --checkpoint-sha "$sha" --architecture "$TOK/architecture.json" --tokenizer "$TOK/tokenizer.json" --tokenizer-sha 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c --out "exp-$item" > "exp-$item.log" 2>&1
panel=("$PY" -P -s sft_panel_x.py --tokenizer "$TOK/tokenizer.json" --records "$E/admitted.jsonl" --chunk 6 --ckpt "out-$item/final.pt" --export "exp-$item")
"${panel[@]}" --sampler t75 --out "seeds/panel-${item}t75" > "seeds/${item}t75.log" 2>&1
"${panel[@]}" --sampler greedy --out "seeds/panel-${item}g" > "seeds/${item}g.log" 2>&1
"${panel[@]}" --sampler greedy --only-extra --extra-questions loop_eval_questions.jsonl --chunk 4 --out "seeds/loop-$item" > "seeds/loop-$item.log" 2>&1
[[ -f seeds/panel-${item}t75/summary.json && -f seeds/panel-${item}g/summary.json && -f seeds/loop-$item/summary.json && $(wc -l < "seeds/loop-$item/generations.jsonl" | tr -d "[:space:]") == 400 ]] || { echo 'incomplete output' >&2; exit 1; }
touch "seeds/$item.loopdone"
printf "SUCCESS\n" > "$attempt/status"
