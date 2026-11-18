#!/usr/bin/env bash
# Finish item06's missing scores, never resume its trainer or replace prior scores.
set -euo pipefail
R=/srv/wNVM/AI_Agent_Runtime
Q=$R/t64-gpu2-queue
E=$R/t64-d640-posttrain-run/eval_gpu2
D=$R/t64-d640-posttrain-run-s1997
CE=$R/t64-d640-posttrain-run-s1997-ce/eval_gpu2
CODE=/srv/wrx-windows/E/z-src/tensor64-review-main
TOK=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
OUT=$D/eval_gpu2/lead_23d_20261118
CKPT=$D/sft/final.pt
EXPORT=$D/eval_gpu2/export
PY=/home/tech/t64-venv/bin/python
GPU=GPU-67dee5f9-d668-a5de-60c4-44fc348051f3
[[ -e /proc/$PPID/fd/9 && $(readlink /proc/$PPID/fd/9) == "$Q/.runner.lock" ]]
[[ ${CUDA_VISIBLE_DEVICES:-} == 2 && ${CUDA_DEVICE_ORDER:-} == PCI_BUS_ID ]]
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$GPU" ]]
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
[[ ! -e "$OUT" ]]
# Verify the recovered 23b artifacts, without rerunning its GPU generation.
sha256sum -c <<'RECOVERY'
e46373ff2aa7665c2cb22a086fabcaba9a37127f4e9b40c72aaf36a2bfc3a02b  /srv/wNVM/AI_Agent_Runtime/t64-kd-ce/run1/answers_fixed95/answers.jsonl
e41844a6010d96f02390ecbeed07e09fcbe92a76349660ea9c43bd8b9b516e78  /srv/wNVM/AI_Agent_Runtime/t64-kd-ce/run1/answers_fixed95/summary.json
460f74d362c805dcd2ae0a331604eaf8e8da992bbf6fd344c7062f3eb063bada  /srv/wNVM/AI_Agent_Runtime/t64-kd-ce/run1/answers_fixed95/ANSWERS_READABLE.md
RECOVERY
sha256sum -c <<SUMS
c6c717627efc587019d2fcba04f218766aa560019bedb28d13f6bad88dd42e09  $CKPT
098898dead41e278721f73e13932723a09a33cb95e7e048acb97c6ec2e8a23ed  $E/cond_gap_nll_b_cuda2.py
62a96f1343b60be094001cbd48970f088741c0ec2bd2207b980b6d0d55715a4c  $E/sets/panel391_ids.jsonl
6ad6d30bc8362e174313a57a47495a4339fcb9e1695214096519803e679194b7  $E/sets/heldout200_full.jsonl
1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13  $E/sets/fixed95.jsonl
27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611  $TOK
SUMS
"$PY" - "$EXPORT" "$CE" <<'PY'
import hashlib, json, pathlib, sys
root, ce = map(pathlib.Path, sys.argv[1:])
m = json.loads((root / "manifest.json").read_text())
c = json.loads((ce / "export/manifest.json").read_text())
assert c["checkpoint_sha256"] == "38e4c26963dd0e4c3d0a7178edfad1e6d66f423c399646028ada84b2c3ae78e3"
assert m["checkpoint_sha256"] == "c6c717627efc587019d2fcba04f218766aa560019bedb28d13f6bad88dd42e09"
assert m["schema"] == c["schema"] == "t64-g3-export-v1"
assert m["context"] == c["context"] == 256
for k in ("architecture_sha256", "tokenizer_sha256"):
    assert m[k] == c[k], k
assert m["tokenizer_sha256"] == "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
assert m["files"]
for name, record in m["files"].items():
    path = root / name
    assert pathlib.Path(name).name == name and path.stat().st_size == record["bytes"], name
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == record["sha256"], name
PY
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
"$PY" -c 'import torch; assert torch.cuda.device_count() == 1 and "3090" in torch.cuda.get_device_name(0)'
mkdir "$OUT"
cd "$E"
export PYTHONPATH="$CODE" PYTHONDONTWRITEBYTECODE=1
for panel in panel391 heldout200; do
    case "$panel" in
        panel391) setfile=panel391_ids ;;
        heldout200) setfile=heldout200_full ;;
    esac
    timeout --kill-after=30s 10m "$PY" cond_gap_nll_b_cuda2.py \
        --ckpt "$CKPT" --export "$EXPORT" --tokenizer "$TOK" \
        --heldout "$E/sets/$setfile.jsonl" --train "$E/sets/fixed95.jsonl" \
        --out "$OUT/score_$panel" --device cuda --batch 24
done
sha256sum "$OUT"/score_*/*.json*
