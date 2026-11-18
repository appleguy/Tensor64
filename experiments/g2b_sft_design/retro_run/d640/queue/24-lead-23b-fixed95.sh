#!/usr/bin/env bash
# Execute only via the existing serialized WRX80 GPU2 runner.
set -euo pipefail
R=/srv/wNVM/AI_Agent_Runtime
Q=$R/t64-gpu2-queue
E=$R/t64-d640-posttrain-run/eval_gpu2
D=$R/t64-kd-ce/run1
G=$R/t64-d640-eval-code/experiments/g2b_evaluation_v1/gate_panel.jsonl
T=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
GPU=GPU-67dee5f9-d668-a5de-60c4-44fc348051f3
CKPT=$D/sft/final.pt
EXPORT=$D/score/export
OUT=$D/answers_fixed95
PY=/home/tech/t64-venv/bin/python
export CKPT EXPORT OUT
[[ -e /proc/$PPID/fd/9 && $(readlink /proc/$PPID/fd/9) == "$Q/.runner.lock" ]]
[[ ${CUDA_VISIBLE_DEVICES:-} == 2 && ${CUDA_DEVICE_ORDER:-} == PCI_BUS_ID ]]
[[ $(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader) == "$GPU" ]]
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
[[ ! -e "$OUT" ]]
sha256sum --check <<SUMS
a051fd5b053520eb29597299cba258460069fcdc71ed4898a35bbe0ee688a327  $Q/23b-answers-kdce.sh
67ad9ff2b41af63c80b1bacec814574f2d0fa63e955e3458c761a3f3a1fb73f2  $E/review_pack_cuda2.py
1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13  $E/sets/fixed95.jsonl
3851eb81335519921b70c281eb11b2a99d737e6a08119526e4039e704fcaaa53  $G
27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611  $T
ea44c5f7cba743e170c2514ff1fe96d4de6fcfacefa652ad5205e2fba397df0f  $CKPT
SUMS
"$PY" - "$EXPORT" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
assert manifest["schema"] == "t64-g3-export-v1"
assert manifest["context"] == 256
assert manifest["checkpoint_sha256"] == "ea44c5f7cba743e170c2514ff1fe96d4de6fcfacefa652ad5205e2fba397df0f"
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
# The original job forces CUDA ordinal 2 under inherited PCI_BUS_ID order.
# Verify the actual CUDA device model as well before passing it control.
"$PY" -c 'import torch; assert torch.cuda.device_count() == 1 and "3090" in torch.cuda.get_device_name(0)'
timeout --kill-after=30s 30m bash "$Q/23b-answers-kdce.sh"
"$PY" - "$OUT" "$G" "$E/sets/fixed95.jsonl" <<'PY'
import collections, json, pathlib, sys
out, gate, fixed = map(pathlib.Path, sys.argv[1:])
def read(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
g, f = read(gate), read(fixed)
gids = {r["id"] for r in g}
expected = [(r["id"], r["question"], r["neutral_reference"], r["answer_cap_tokens"]) for r in g]
expected += [(r["id"], r["question"], r["answer"], 64) for r in f if r["id"] not in gids]
rows = read(out / "answers.jsonl")
assert len(expected) == 95 and len({r[0] for r in expected}) == 95
assert [(r["id"], r["question"], r["reference"], r["cap"]) for r in rows] == expected
assert all(0 <= r["n_tokens"] <= r["cap"] for r in rows)
stops = collections.Counter(r["stop"] for r in rows)
assert stops.keys() <= {"eos", "eot", "cap"}
s = json.loads((out / "summary.json").read_text())
assert (s["items"], s["eos"], s["cap"]) == (95, stops["eos"], stops["cap"])
print("Validated 95 frozen inputs and stop counts:", dict(stops))
PY
sha256sum "$OUT"/{answers.jsonl,summary.json,ANSWERS_READABLE.md}
