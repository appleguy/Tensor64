# Released GPU window — t64-training / t64-codesign

Run only after the GPU owners release GPU0/GPU1 and checkpoint/infra work finishes. October 23 estimates (GPU0 about 9:05 PM PDT, GPU1 about 9:10 PM PDT) are not admission. GPU2 remains reserved. This branch used CPU/MPS only, no SSH. Review/integrate first; use the normal visible Windows training session and Torch 2.14.1 compiled venv.

Target: CDB3-MoE, shared F704 + 10 × F640 top-1, `per_layer` tied routing, `prev_token_early`, Engram tables. **32×16 means batch 32 × accumulation 16, sequence 256**, 131,072 tokens/step, on a 24 GB 4090. QAT starts at 0.85 of measured steps. Full tables may OOM: record peak allocation/headroom; changing geometry creates a separately labeled experiment.

PowerShell, from the owners' staged checkout (fresh output names; no existing job/output edits):

```powershell
$py = 'T:\z-scratch\t64q1\torch_upgrade_20261020\venv\Scripts\python.exe'
$out = 'F:\Tensor64\runs\opt_ab_20261023'
New-Item -ItemType Directory -Force $out | Out-Null
& $py -c "import torch; print(torch.__version__)"
# GPU0, after release; stop the sequence on any nonzero LASTEXITCODE:
& $py experiments/t64_quality/opt_ab/verify_numerics.py --device cuda:0
& $py experiments/t64_quality/opt_ab/run_ab.py --device cuda:0 --preset conservative --steps 100 --warmup 2 --seed 1997 --log-every 10 --output "$out\g0_cdb3_conservative.json"
& $py experiments/t64_quality/opt_ab/run_ab.py --device cuda:0 --preset aggressive --steps 100 --warmup 2 --seed 1997 --log-every 10 --output "$out\g0_cdb3_aggressive.json"
# GPU1, separately after release; these are stack screens, not dense controls:
& $py experiments/t64_quality/opt_ab/verify_numerics.py --device cuda:1
& $py experiments/t64_quality/opt_ab/run_ab.py --device cuda:1 --preset conservative --steps 100 --warmup 2 --seed 1997 --log-every 10 --output "$out\g1_cdb3_conservative.json"
& $py experiments/t64_quality/opt_ab/run_ab.py --device cuda:1 --preset aggressive --steps 100 --warmup 2 --seed 1997 --log-every 10 --output "$out\g1_cdb3_aggressive.json"
```

Presets compile the model with `max-autotune-no-cudagraphs`. Both synthetic A/B arms share seed, data stream/hash, stack, architecture, optimizer and QAT schedule. Check **all 100 measured steps** (and warmup): finite NLL, total loss and gradient norm; exact-math loss/NLL relative difference ≤1e-3, no absolute slack. Receipt `PASS` with fewer steps is smoke only. Numeric variants record the relative check as diagnostic; the long fixed-set pilot gates quality. Throughput is **marginal per logging interval**, never since-start; initial compilation and the QAT recompilation interval may be slow. CPU/MPS receipts are reference evidence only. Peak allocated memory is cumulative maximum, not free memory. BF16 reassociation from grouped/packed GEMMs or SDPA can change loss through changed reduction order; a short screen cannot qualify these flags.

Before real **H6 Engram × MoE 2×2** or **N3B paired** launches, t64-training freezes one literal flag set, source/stack, seed and real data-stream hash in the launch record. **Every scientific arm uses that identical set.** Start H6 with conservative (`defer_telemetry,fused_ce_chunked,pinned_prefetch`); it is common to Engram/MoE on/off arms. N3B can add `moe_fast_compact,engram_vector_hash` only if both architectures support them and the compiled screen passes. No Engram flag in either arm if either lacks Engram. **U-dense and A2 s1997 dense controls stay on their existing no-flag stacks.** The kit's baseline-vs-optimized screen is separate from these scientific pairs. Optional `--pair-plan FILE` records the predeclared scientific pairing; its corpus hash is declared provenance, not the synthetic screen hash (schema in README).

Pending numeric flags (grouped/Triton MoE, explicit SDPA backends/GQA, packed projections) stay out of aggressive until an owner-operated **200M-token matched pilot** has fixed-set NLL within **0.002 absolute** of baseline/conservative, equal training tokens/seed/data/recipe/stack, and **zero non-finite throughout both pilots**. Use the existing fixed-set evaluator, not synthetic NLL. Export [the proof schema](README.md), rerun the 100-step screen with the chosen `--flags` and `--fixed-set-nll FILE`; the receipt validates both gates. Grouped MoE replaces compact; do not enable both. Sparse Adam stays excluded until real CUDA+compile parity; CPU Inductor evidence does not qualify CUDA. `fused_ce_bf16` remains excluded and must never differ within a pair. Deferred scatter/QAT caches refuse compile; no eager substitution in a compiled pair.

Rollback: restart a separate run with **all added flags OFF**, preserve the accepted compile recipe, source/checkpoint/optimizer/sampler state and seed; never toggle mid-accumulation. This restores baseline model installation and checkpoint keys. Keep the WRX80 20 GiB E: reserve. Numerical checks, async prefetch lifetime/overlap, full-table memory and checkpoint portability remain owner-operated GPU gates; see [audit](../../../docs/research_notes/kernel_opt_20261023/AUDIT_FOLLOWUP.md).
