#!/bin/bash
# Runs ON the pod (stage 2 of the RunPod capacity ladder). Extracts the archived repo closure, verifies the staged inputs,
# builds the venv on the image's torch 2.9.1 (system site packages), links the val aliases the trainer expects.
set -e
cd /workspace/probe
mkdir -p repo && tar -xf repo.tar -C repo
cd /workspace/data
ln -sf val_fineweb.bin val_tinystories.bin
ln -sf val_fineweb.bin val_instruct.bin
sha256sum -c /workspace/probe/expected_data.sha256
cd /workspace/probe
python -m venv --system-site-packages /workspace/probe/venv
/workspace/probe/venv/bin/python -m pip install --no-cache-dir -q numpy==2.2.6 tokenizers==0.22.1 2>&1 | tail -2
/workspace/probe/venv/bin/python -c 'import torch,numpy,tokenizers,triton; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0)); print("numpy",numpy.__version__,"tokenizers",tokenizers.__version__,"triton",triton.__version__)'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace | tail -1
