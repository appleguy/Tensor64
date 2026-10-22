#!/bin/bash
# Runs ON the pod. Cloud arm of the 1B-token upcycle pair (U-MoE): corpus-free window replay from the step-25000 sampler state.
# Expects /workspace/u/{repo.tar,ckpt/latest.pt,windows/{x,y,left}.npy+val.npz,tokenizer/tokenizer.json,SHA256SUMS}. Local control = U-dense (same windows).
set -e
cd /workspace/u
sha256sum -c SHA256SUMS
mkdir -p repo run_u_moe data_dummy && tar -xf repo.tar -C repo
[ -d venv ] || python -m venv --system-site-packages venv
venv/bin/python -m pip install --no-cache-dir -q numpy==2.2.6 tokenizers==0.22.1 2>&1 | tail -2
cp -n ckpt/latest.pt run_u_moe/latest.pt
cd repo
PYTHONPATH=/workspace/u/repo nohup /workspace/u/venv/bin/python -u experiments/t64_quality/train_t64cs.py \
  --data-dir /workspace/u/data_dummy --tokenizer /workspace/u/tokenizer --no-persona-eval \
  --window-replay /workspace/u/windows --save-dir /workspace/u/run_u_moe \
  --mix general=0.938407,simplewiki=0.016798,facts=0.044795 \
  --steps 32629 --batch-size 32 --grad-accum 16 --seq-len 256 --lr 0.002 --warmup 1000 --reset-optimizer --rewarm-steps 200 --min-lr-frac 0.1 \
  --qat-start-frac 0.85 --max-exposure 4.0 --log-every 50 --val-every 1000 --val-seqs 64 --ckpt-every 5000 --keep-ckpts 1 --seed 1996 --qat-bits 4 \
  --lr-schedule wsd --wsd-cooldown-frac 0.1 \
  --arch '{"capacity_factor": 2.0, "core_resident": false, "d_model": 512, "engram_after_step": 0, "engram_v2": {"d_head": 64, "heads": 4, "orders": [2, 3], "rows": [1179648, 1966080], "seed": 0, "table_bits": 4}, "expert_ffn_hidden": 640, "head_dim": 64, "kv_share_loops": true, "loops": 2, "loops_per_group": [2, 2, 2, 2, 2], "moe_route_source": "prev_token_early", "moe_telemetry": true, "moe_top1_raw_gate": true, "n_groups": 5, "n_heads": 8, "n_kv_heads": 2, "n_physical_layers": 2, "num_experts": 10, "route_mode": "per_layer", "shared_ffn_hidden": 704, "top_k": 1, "use_engram": false, "use_moe": true}' \
  > /workspace/u/u_moe.log 2>&1 &
echo "STARTED pid $! $(date -u +%FT%TZ)"
