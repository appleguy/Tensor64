# Optimization A/B kit

Python is required for PyTorch model/autograd/optimizer/stream integration. Native Torch grouped GEMM, SDPA and AdamW are preferred; no dependency installation or GPU auto-selection occurs. This kit reads no corpus/checkpoint or Tensor64-Private files.

`run_ab.py` runs isolated sequential synthetic baseline/optimized workers, identical initialization, data, seed, geometry, LR and schedule. Defaults: CDB3-MoE shared704 + 10×F640 top-1, per_layer/prev_token_early, Engram, batch32/sequence256/accum16, QAT at 0.85, Torch model compile. `conservative.json` is common across H6 on/off arms; `aggressive.json` adds compact MoE and exact Engram hashes. The latest t64-training instruction supersedes the earlier maximal eager preset: numeric reassociation, sparse Adam and bf16 CE remain excluded pending their separate evidence.

For exact-math flags, the screen checks mean NLL and total loss at **every step**, including unlogged steps/warmup, using relative tolerance 1e-3 and no absolute slack; gradients must be finite. At least 100 measured steps are required. `PASS` on a shorter run is `SMOKE_ONLY`. Numeric variants report that relative check as a diagnostic and require finite steps plus the fixed-set pilot gate below. Failed arms/parity exit 1 and write error/FAIL receipts. Existing output paths are refused. CPU/MPS reference results never prove CUDA correctness. Every receipt has `production_qualified=false`: adoption remains with t64-training after GPU evidence/review.

Receipts include stack (Torch/Triton/Python/compile mode/precision/optimizer), source commit/dirty state, seed, effective flags, ordered synthetic data SHA256, per-step loss/NLL/gradient finiteness/QAT/memory, and **marginal interval tok/s only**. No cumulative throughput or average speedup is emitted. Timing includes draws/hash/transfers/forward/backward/flush/clip/update, excludes receipt printing. Sibling `<name>_arms` stores exact jobs and raw results. `dirty=true` identifies precommit evidence. Synthetic Engram V is perturbed to exercise gradients immediately.

CPU reference example (explicitly disable compile for a quick smoke; use a durable path for retained evidence):

```sh
OMP_NUM_THREADS=2 /Volumes/NVM/AI_Agent_Runtime/python/py313-ml/bin/python experiments/t64_quality/opt_ab/run_ab.py --device cpu --model tiny --preset aggressive --compile off --warmup 1 --steps 100 --log-every 20 --output /Volumes/NVM/AI_Agent_Runtime/tmp/zagent/trainopt/example.json
```

`verify_numerics.py --device cpu` covers reference branches only; CUDA checks are operator-only, including 1000 pinned draws, MoE overflow/empty/top-k gradients, QAT bins, GQA and checkpoint reload. `test_run_ab.py` tests negative gate cases. [RUNBOOK.md](RUNBOOK.md) has released-window commands and paired-arm/rollback rules.

## Fixed-set pilot evidence

Numerics-changing flags remain `FIXED_SET_NLL_REQUIRED` after a short screen. A real 200M-token pilot must use the existing fixed-set evaluator and zero-nonfinite tripwires throughout; **synthetic screen NLL is not this evidence**. `--fixed-set-nll FILE` imports this JSON (copy full `recipe` and `stack` objects from a matching screen; do not use these placeholders):

```json
{
  "baseline_preset": "conservative",
  "eval_data_hash": "<64-character SHA256 of the fixed evaluation set>",
  "baseline": {
    "tokens": 200000000, "nonfinite": 0, "nll": 2.800,
    "seed": 1997, "data_hash": "<64-character training stream SHA256>",
    "flags": ["defer_telemetry", "fused_ce_chunked", "pinned_prefetch"],
    "stack": {"torch": "<actual>", "triton": "<actual>", "python": "<actual>", "compile": "model", "compile_mode": "max-autotune-no-cudagraphs", "precision": "bf16-autocast", "optimizer": "AdamW"},
    "recipe": {"arch": "<full architecture object>", "batch": [32, 256, 16], "lr": 0.002, "qat_start_frac": 0.85}
  },
  "candidate": {
    "tokens": 200000000, "nonfinite": 0, "nll": 2.801,
    "seed": 1997, "data_hash": "<same training stream SHA256>",
    "flags": ["<exact candidate flags>"],
    "stack": "<same full stack object>",
    "recipe": "<same full recipe object>"
  }
}
```

Both arms need equal ≥200M tokens, same seed/data hash/recipe/stack, zero nonfinite, finite fixed-set NLL, absolute delta ≤0.002. `baseline_preset:"baseline"` alternatively requires baseline flags `[]`. Imported candidate flags/seed/full stack/recipe must match the new 100-step screen. Source proof is embedded in the receipt; this validates declared evidence, not authenticity. Keep evaluator/pilot source receipts with it for t64-training review.

Optional scientific `--pair-plan FILE` schema: `{"pair_id":"H6","arms":["Engram-off_MoE-off","Engram-on_MoE-off","Engram-off_MoE-on","Engram-on_MoE-on"],"flags":["defer_telemetry","fused_ce_chunked","pinned_prefetch"],"seed":1997,"data_hash":"<real training stream SHA256>"}`. It freezes literal common flags before launch and records declared corpus provenance; it does not launch real pairs. Dense control names with nonempty flags are refused. Owners retain all GPU admission and real training integration.
