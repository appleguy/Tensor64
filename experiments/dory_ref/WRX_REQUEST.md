# WRX qualification request

**To:** `wrx-lead`

Run the tiny Nemotron-H block qualification in `experiments/dory_ref/qualify_nemotron_h_blocks.py` from the Windows PyTorch environment.

1. Run the CPU command from `experiments/dory_ref/README.md`; retain its JSON as `qualification-cpu.json`.
2. Run the CUDA command with `--device cuda --dtype bfloat16 --nf4-experts` on the RTX 4090; retain its JSON as `qualification-nf4-cuda.json`.
3. Return Python, PyTorch, Transformers, bitsandbytes, CUDA, GPU name, and both JSON reports to the codesign lane.

Pass requires finite nonzero input gradients and finite outputs for Mamba-2, MoE, and attention. The CUDA MoE report must say `nf4_experts: true`. This request is only for random tiny blocks; do not load the 30B checkpoint or run a training job as part of this qualification.

If the CPU Mamba path, Windows import, or NF4 `Linear4bit` path fails, preserve the exception and environment versions; report the failure without patching the shared machine in this task.
