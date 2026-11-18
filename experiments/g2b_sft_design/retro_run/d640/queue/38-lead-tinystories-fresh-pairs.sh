#!/usr/bin/env bash
# Same-runtime CE parent vs completed TinyStories continuation on newly authored stories.
set -Eeuo pipefail
umask 077
R=/srv/wNVM/AI_Agent_Runtime
Q=$R/t64-gpu2-queue
S=$R/t64-d640-tinystories-pilot-20261118
P=$R/t64-d640-posttrain-run-s1997-ce
TOK=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
GPU=GPU-67dee5f9-d668-a5de-60c4-44fc348051f3
D=$S/fresh-story-v1
PANEL=$D/fresh_story_openings_v1.jsonl
EVAL=$D/eval_tinystories_continuation.py
MODEL=772042804308ba2c857ecebb4fff7904315d75bd009d13ac74377212c75e2a55
OUT=$D/pairs
QAT=$S/engram-qk-check.12APCR/runtime_qat.py
[[ -e /proc/$PPID/fd/9 && $(readlink /proc/$PPID/fd/9) == "$Q/.runner.lock" ]]
grep -Eq ' 31-lead-tinystories-ce-pilot\.sh rc=0$' "$Q/done/status.log"
grep -Eq ' 37-lead-engram-order-ablation\.sh rc=0$' "$Q/done/status.log"
[[ $(nvidia-smi -i "$GPU" --query-gpu=index --format=csv,noheader) == 2 ]]
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
[[ ! -e "$OUT" ]]
sha256sum --check --strict <<PINS
c2fcdee824253639bcbbb74944435e6093e816ce96e016c7e4133b18a425cb14  $QAT
e9530bf298df60bdff51dc6a1fb1380f56dc26ec883cbb8187a558ea8bba21a9  $EVAL
2470ce74c0996e9b80e614035238f327d58a15f8b562694ffd77165b56d53d8c  $PANEL
c95c420e18cfbc529a866c25e7f482b90c5f85ff836ba33ec2c25aa12f741b36  $S/story-eval-a7e651b6.tar.gz
PINS
PY=/home/tech/t64-venv/bin/python
runtime=$(mktemp -d "$S/engram-runtime.XXXXXX")
trap 'rm -rf -- "$runtime"' EXIT
tar -xf "$S/story-eval-a7e651b6.tar.gz" -C "$runtime"
export CUDA_VISIBLE_DEVICES="$GPU" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$S/code:$runtime" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
timeout --kill-after=30s 25m "$PY" - "$QAT" "$EVAL" --authored --panel "$PANEL" \
    --tokenizer "$TOK" --base "$P/sft/final.pt" --candidate "$S/out/final.pt" --candidate-sha "$MODEL" \
    --rope-export "$P/eval_gpu2/export" --out "$OUT" <<'PYTHON'
import importlib.util
import runpy
import sys
import torch

assert torch.cuda.device_count() == 1 and "3090" in torch.cuda.get_device_name(0)
name = "experiments.t64_quality.runtime_qat"
spec = importlib.util.spec_from_file_location(name, sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
rnd = torch.Generator().manual_seed(1996)
for length, bound in ((64, 8191), (256, 32767)):
    lhs = torch.randint(-bound, bound + 1, (1, 8, 4, length), generator=rnd)
    rhs = torch.randint(-127, 128, (1, 8, length, 5), generator=rnd)
    lhs[..., 0, :] = bound
    rhs[..., 0], rhs[..., 1] = 127, -127
    if not torch.equal(module._attention_dot(lhs.cuda(), rhs.cuda()).cpu(), (lhs @ rhs).float()):
        raise RuntimeError("CUDA exact dot canary disagrees with CPU int64")
print("CUDA exact dot canary pass", flush=True)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
PYTHON
[[ $(wc -l < "$OUT/parent.jsonl") == 12 && $(wc -l < "$OUT/continued.jsonl") == 12 ]]
sha256sum "$OUT/parent.jsonl" "$OUT/continued.jsonl" "$OUT/binding.json" > "$OUT/pairs.sha256"
cat "$OUT/pairs.sha256"
