set -e
cd /workspace/probe
python -m venv --system-site-packages /workspace/probe/venv
/workspace/probe/venv/bin/python -m pip install --no-cache-dir -q numpy==2.2.6 tokenizers==0.22.1 2>&1 | tail -3
/workspace/probe/venv/bin/python -c 'import torch,numpy,tokenizers,triton; print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0)); print("numpy",numpy.__version__,"tokenizers",tokenizers.__version__,"triton",triton.__version__)'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /workspace | tail -1
