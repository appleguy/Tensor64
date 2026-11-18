#!/usr/bin/env bash
# Matched parent generation: isolate the trained Engram inference contribution.
set -Eeuo pipefail
umask 077
R=/srv/wNVM/AI_Agent_Runtime
Q=$R/t64-gpu2-queue
S=$R/t64-d640-tinystories-pilot-20261118
P=$R/t64-d640-posttrain-run-s1997-ce
TOK=/srv/wrx-windows/E/Tensor64/d640-8k-frozen/tokenizer.json
GPU=GPU-67dee5f9-d668-a5de-60c4-44fc348051f3
EVAL=$S/engram-generate-a5710ab9.py
OUT=$S/engram-generation-pairs
QAT=$S/engram-qk-check.12APCR/runtime_qat.py
ENTRY=$S/code/experiments/g2b_sft_design/retro_run/d640/eval_tinystories_continuation.py
[[ -e /proc/$PPID/fd/9 && $(readlink /proc/$PPID/fd/9) == "$Q/.runner.lock" ]]
grep -Eq ' 33-lead-tinystories-console-pairs\.sh rc=0$' "$Q/done/status.log"
grep -Eq ' 35-lead-tinystories-engram-fp64-dots\.sh rc=0$' "$Q/done/status.log"
[[ $(nvidia-smi -i "$GPU" --query-gpu=index --format=csv,noheader) == 2 ]]
[[ -z $(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) ]]
[[ ! -e "$OUT" ]]
sha256sum --check --strict <<PINS
c2fcdee824253639bcbbb74944435e6093e816ce96e016c7e4133b18a425cb14  $QAT
a5710ab9039d7eed39a685be0782a5eb578f41d39e6deed16f791807816635f9  $EVAL
854f8a5a15d95ed36d3ea9d9682e8d25b8d6aed9ac7b5598ea3ed2f5c67429bc  $ENTRY
c95c420e18cfbc529a866c25e7f482b90c5f85ff836ba33ec2c25aa12f741b36  $S/story-eval-a7e651b6.tar.gz
PINS
PY=/home/tech/t64-venv/bin/python
runtime=$(mktemp -d "$S/engram-runtime.XXXXXX")
trap 'rm -rf -- "$runtime"' EXIT
tar -xf "$S/story-eval-a7e651b6.tar.gz" -C "$runtime"
export CUDA_VISIBLE_DEVICES="$GPU" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$S/code:$runtime" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
timeout --kill-after=30s 25m "$PY" - "$QAT" "$EVAL" --panel "$S/records/story_generation_prompts.jsonl" --validation "$S/records/validation.jsonl" \
    --tokenizer "$TOK" --checkpoint "$P/sft/final.pt" --rope-export "$P/eval_gpu2/export" --out "$OUT" <<'PYTHON'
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
[[ $(wc -l < "$OUT/on.jsonl") == 24 && $(wc -l < "$OUT/muted.jsonl") == 24 ]]
sha256sum "$OUT/on.jsonl" "$OUT/muted.jsonl" "$OUT/binding.json" > "$OUT/pairs.sha256"
cat "$OUT/pairs.sha256"
