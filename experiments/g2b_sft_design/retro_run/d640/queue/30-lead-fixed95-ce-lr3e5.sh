#!/usr/bin/env bash
# Execute only via the existing serialized WRX80 GPU2 runner.
set -euo pipefail
R=/srv/wNVM/AI_Agent_Runtime
Q=$R/t64-gpu2-queue
E=$R/t64-d640-posttrain-run/eval_gpu2
D=/srv/wNVM/datasets/tensor64/t64-d640-posttrain-run-s1997-ce-lr3e5
G=$R/t64-d640-eval-code/experiments/g2b_evaluation_v1/gate_panel.jsonl
T=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
GPU=GPU-67dee5f9-d668-a5de-60c4-44fc348051f3
CKPT=$D/sft/final.pt
EXPORT=$D/eval_gpu2/export
OUT=$D/answers_fixed95
PY=/home/tech/t64-venv/bin/python
export CKPT EXPORT OUT
[[ -e /proc/$PPID/fd/9 && $(readlink /proc/$PPID/fd/9) == "$Q/.runner.lock" ]]
[[ ${CUDA_VISIBLE_DEVICES:-} == 2 && ${CUDA_DEVICE_ORDER:-} == PCI_BUS_ID ]]
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$GPU" ]]
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
[[ ! -e "$OUT" ]]
sha256sum --check <<SUMS
80dee8c7fa36fa61a0c2bf0b3e31290c0840433c7a4d5e813ea79695b44d7de6  $Q/static/postprocess_fixed95.py
67ad9ff2b41af63c80b1bacec814574f2d0fa63e955e3458c761a3f3a1fb73f2  $E/review_pack_cuda2.py
1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13  $E/sets/fixed95.jsonl
3851eb81335519921b70c281eb11b2a99d737e6a08119526e4039e704fcaaa53  $G
27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611  $T
29fbf7cb97337c2d45dec23903c9d8ab429e898023b1224e1a9024ea42a260f6  $CKPT
SUMS
"$PY" - "$EXPORT" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
assert manifest["schema"] == "t64-g3-export-v1"
assert manifest["context"] == 256
assert manifest["checkpoint_sha256"] == "29fbf7cb97337c2d45dec23903c9d8ab429e898023b1224e1a9024ea42a260f6"
assert manifest["tokenizer_sha256"] == "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
assert manifest["architecture_sha256"] == "315ec5b67d99d98d2f25f4c19b49f1ddad15d64aab5cedce488774a0ce3b20bf"
assert manifest["files"]
for name, record in manifest["files"].items():
    assert name == pathlib.Path(name).name
    file = root / name
    assert file.stat().st_size == record["bytes"], name
    with file.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == record["sha256"], name
PY
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
# Match 23c's generation contract for the retained 3e-5 CE arm; no training.
grep -Eq ' 29-lead-23c-fixed95-ce\.sh rc=0$' "$Q/done/status.log"
printf '%s  %s\n' ade5d3d5518c00aebac891559ae5361b7dac99626294c6277f74b38c6d32471f "$R/t64-d640-posttrain-run-s1997-ce/answers_fixed95/answers.jsonl" | sha256sum -c -
"$PY" -c 'import torch; assert torch.cuda.device_count() == 1 and "3090" in torch.cuda.get_device_name(0)'
cd "$E"
export PYTHONPATH=/srv/wrx-windows/E/z-src/tensor64-review-main PYTHONDONTWRITEBYTECODE=1
timeout --kill-after=30s 30m "$PY" review_pack_cuda2.py answers \
    --ckpt "$CKPT" --export "$EXPORT" --tokenizer "$T" --gate "$G" \
    --fixed95 "$E/sets/fixed95.jsonl" --out "$OUT" --device cuda --batch 95
"$PY" "$Q/static/postprocess_fixed95.py" "$OUT" "$G" "$E/sets/fixed95.jsonl" --write-readable
