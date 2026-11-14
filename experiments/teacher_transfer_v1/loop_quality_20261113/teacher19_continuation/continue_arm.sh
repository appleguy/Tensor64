#!/bin/bash
# Post-training only. Never runs the original recipe or trainer.
set -euo pipefail
[[ $# == 3 && $3 == --notify-verified && $1 =~ ^[a-z0-9]{8,24}$ ]] || { echo invalid-arguments >&2; exit 2; }
id=$1; arm=$2
case "$arm" in
 sqqwen) gpu=0; uuid=GPU-2032d9d2-0a99-8395-db50-f6351549c1e2; run=t19v2.sqqwen.seed19.sqqwen19.gpu0.ztO9ZnoS; final=6b68ade24dc55802f73ca12abb0371f48cf637eea6b513a3b4c1a303ee641878 ;;
 sqnemo) gpu=1; uuid=GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9; run=t19v2.sqnemo.seed19.sqnemo19.gpu1.EHZKycWr; final=afa00319ecdd0330b263ae3e2406ae00b92654b29023af02152e3395b5e1476e ;;
 *) echo invalid-arm >&2; exit 2 ;;
esac
T=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume
E=/srv/wrx-windows/E/Tensor64/b-vi34-sft
S=$T/code-t19v2-e3d0a609
TOK=/srv/wrx-windows/E/Tensor64/g2b-prod-frozen
PY=/home/tech/t64-venv/bin/python
R=$T/teacher19-continuations
A=$R/$id/$arm
QL=$T/seeds/quality-queue-19
item=${arm}19
cd "$T"
[[ -d $A && $(cat "$A/status") == PREPARED ]] || { echo attempt-not-prepared >&2; exit 1; }
locked=0
status() { printf '%s\n' "$1" > "$A/status.tmp"; mv "$A/status.tmp" "$A/status"; }
finish() { rc=$?; trap - EXIT; if ((rc)); then status "ERROR rc=$rc"; fi; if ((locked)); then rmdir "$QL/gpu${gpu}.lock" || true; fi; exit "$rc"; }
trap finish EXIT
exec >"$A/continuation.log" 2>&1
printf 'continuation=%s arm=%s original_run=%s final_sha256=%s pid=%s\n' "$id" "$arm" "$run" "$final" "$$"
printf '%s\n' "$$" > "$A/pid"
status RUNNING
# Never clear or reuse historical claims; this new exclusive claim survives errors.
mkdir "$R/claims/$arm" || { echo continuation-claim-exists >&2; exit 1; }
printf '%s\n' "$id" > "$R/claims/$arm/continuation"
for p in "exp-$item" "exp-$item.log" "seeds/loop-$item" "seeds/$item.loopdone" "seeds/panel-${item}g" "seeds/panel-${item}t75" "seeds/${item}g.log" "seeds/${item}t75.log" "seeds/loop-$item.log"; do [[ ! -e $p ]] || { echo "collision $p" >&2; exit 1; }; done
[[ $(df -Pk . | awk 'NR==2{print $4}') -ge 40000000 ]] || { echo space-below-40GB >&2; exit 1; }
mkdir "$QL/gpu${gpu}.lock" || { echo gpu-claim-exists >&2; exit 1; }; locked=1
actual=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $actual == "$uuid" ]] || { echo gpu-uuid-mismatch >&2; exit 1; }
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
if grep -Fxq "$uuid" <<< "$apps"; then echo gpu-occupied >&2; exit 1; fi
export CUDA_VISIBLE_DEVICES=$gpu PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$S PYTHONDONTWRITEBYTECODE=1
check_final() { printf '%s  %s\n' "$final" "out-$item/final.pt" | sha256sum -c; }
check_final
CUDA_VISIBLE_DEVICES= "$PY" -P -s -m experiments.g2b_sft_design.export_g3_checkpoint --checkpoint "out-$item/final.pt" --checkpoint-sha "$final" --architecture "$TOK/architecture.json" --tokenizer "$TOK/tokenizer.json" --tokenizer-sha 21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c --out "exp-$item" > "exp-$item.log" 2>&1
panel=("$PY" -P -s sft_panel_x.py --tokenizer "$TOK/tokenizer.json" --records "$E/admitted.jsonl" --chunk 6 --ckpt "out-$item/final.pt" --export "exp-$item")
check_final
"${panel[@]}" --sampler t75 --out "seeds/panel-${item}t75" > "seeds/${item}t75.log" 2>&1
check_final
"${panel[@]}" --sampler greedy --out "seeds/panel-${item}g" > "seeds/${item}g.log" 2>&1
check_final
"${panel[@]}" --sampler greedy --only-extra --extra-questions loop_eval_questions.jsonl --chunk 4 --out "seeds/loop-$item" > "seeds/loop-$item.log" 2>&1
[[ -f seeds/panel-${item}t75/summary.json && -f seeds/panel-${item}g/summary.json && -f seeds/loop-$item/summary.json && $(wc -l < "seeds/loop-$item/generations.jsonl" | tr -d '[:space:]') == 400 ]] || { echo incomplete-output >&2; exit 1; }
printf 'original_run=%s\ncontinuation=%s\nfinal_sha256=%s\n' "$run" "$id" "$final" > "$A/manifest"
sha256sum "seeds/panel-${item}t75/summary.json" "seeds/panel-${item}g/summary.json" "seeds/loop-$item/summary.json" "seeds/loop-$item/generations.jsonl" >> "$A/manifest"
status SUCCESS
