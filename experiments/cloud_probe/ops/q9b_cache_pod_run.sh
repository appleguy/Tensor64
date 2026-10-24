#!/bin/bash
# Runs ON a RunPod pod (ledger 95366060, rules R1-R6). Usage: q9b_cache_pod_run.sh setup | phaseA | phaseB "<chunk ids>"
# Layout: /workspace/q9b/{bundle.tar,SHA256SUMS}; packet/ projection.npy code/ weights/ chunks/ sent/ chunk0_check/
set -e
Q=/workspace/q9b; cd $Q
REV=68c46c4b3498877f3ef123c856ecfde50c39f404
LABEL=qwen3.5-9b-base-68c46c4b-bf16
PY=$Q/venv/bin/python
run_cache() { # <chunk-dir> <extra args...>
  local d=$1; shift
  PYTHONPATH=$Q/code $PY -u $Q/code/t64_cache_hf.py --packet $Q/packet --projection $Q/projection.npy --model-dir $Q/weights \
    --chunk-dir $d --label $LABEL --dtype bf16 --head fp32 --min-tok-s 700 --max-chunk-wall-s 600 "$@"
}
case "$1" in
setup)
  sha256sum -c SHA256SUMS && tar -xf bundle.tar
  [ -d venv ] || python3 -m venv --system-site-packages venv
  # R2: exact engine pins; if torch 2.11.0+cu128 cannot be installed, keep the image torch and say so (pod chunks then need R3 with the version difference reported)
  $PY -m pip install --no-cache-dir -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2 || echo TORCH_PIN_FAILED
  # the classic image ships torchvision/torchaudio built for torch 2.4.1; with torch 2.11 they break transformers' Qwen import ("operator torchvision::nms does not exist"), pin the matching torchvision into the venv
  $PY -m pip install --no-cache-dir -q --no-deps torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
  $PY -m pip install --no-cache-dir -q transformers==5.20.2 flash-linear-attention numpy tokenizers huggingface_hub safetensors 2>&1 | tail -2
  $PY -c "import torch,transformers;print('ENGINE torch',torch.__version__,'transformers',transformers.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))"
  # fail fast (before the weight download) if the Qwen3.5 modeling import still breaks on a leftover torchvision/torchaudio build
  $PY -c "from transformers.models.qwen3_5 import modeling_qwen3_5;print('IMPORT_OK')" || { echo IMPORT_FAILED; exit 1; }
  $PY - <<PY
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3.5-9B-Base", revision="$REV", local_dir="$Q/weights")
PY
  (cd weights && find . -type f -not -path './.cache/*' -exec sha256sum {} \; | sort -k2) > weights.sha256
  echo SETUP_DONE;;
phaseA) # fresh sentinel (stride 1), then chunk 0 into a SEPARATE dir for the R3 comparison on the Mac
  run_cache $Q/sent --sentinel
  run_cache $Q/chunk0_check --chunks 0
  echo PHASEA_DONE;;
nofla) # R3 fallback: WRX chunks ran the reference-PyTorch path (no flash-linear-attention / causal-conv1d); rerun chunk 0 without the fused kernels
  $PY -m pip uninstall -y -q flash-linear-attention causal-conv1d 2>&1 | tail -1 || true
  run_cache $Q/chunk0_check_nofla --chunks 0
  echo NOFLA_DONE;;
phaseB) # blocks of chunk ids, order as given (R4: descending blocks from 152, ascending inside a block)
  shift; run_cache $Q/chunks --chunks "$@"
  echo PHASEB_DONE;;
esac
