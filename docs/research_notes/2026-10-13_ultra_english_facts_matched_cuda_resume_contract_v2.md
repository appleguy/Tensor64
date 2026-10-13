# Ultra English/Facts: matched training contract and CUDA admission

**Date:** October 13, 2026. **Parent verified corpus state:** `d485870`. **Scope:** model-data A/B only, no programming text, no new authored persona. Canonical repository on Mac Pro `main`; execution host WRX80 native CUDA only.

## Exact trainable comparison

A new independent runner, `experiments/t64_quality/train_english_facts_matched_v1.py`, and pinned recipe, `matched_english_facts_cuda_v2.json`, cover these exact pretraining arms:

| Source | 8K tokenizer | Full manifest SHA-256 | Intended isolation |
|---|---|---|---|
| `E:\Tensor64\corpus-cache\compiled\english_facts_conservative_v1` | SHA `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66` | `3eba0e040a7dda108983bba79c18dd0fa8ddf84a9367d75be188c4d63001036b` | Conservative code screen |
| `E:\Tensor64\corpus-cache\compiled\english_facts_refined_v2` | same | `8057f157bff7cba2a1c30b9ba3864b20abfc4baf31e1e172db8bf76e8caca7ce` | Refined facts restoration |

**Geometry cloned from actual independently read WRX80 G11 `run_meta.json`:** 24,654,336 parameters, `d_model=512`, `n_groups=2`, `n_physical_layers=3`, `loops=2`, 12 effective transformer steps, shared loop KV, 2 KV heads, FFN1792, 8K vocabulary, `use_moe=false`, `use_engram=false`, nonresident grouped core. Confirmed the identical parameter count by creating this model using CPU PyTorch on WRX80. This is a *data-only* comparison; later MoE/Engram architecture studies remain separate. Neither baseline model nor generated persona data is loaded.

**Identical from-scratch seed 1996 and fixed compute:** batch 16, context length 256, gradient accumulation 2, exactly 8,192 **context positions processed** per optimizer step, weighted source family mixture 92% `general` and 8% `reasoning`. Supervised positions can be fewer due to document-boundary masks, so actual supervised-label counts are explicitly recorded and must be compared before interpreting corpus results. Learning-rate cosine schedule with per-stage finite warmup; `AdamW` peak 6e-4, min fraction 0.1, weight decay 0.1, betas (.9, .95), grad clip 1.0. QAT begins after 75% of steps. Separately seeded heldout family validation. **48-step canary warmup is 8 steps**, fixing the legacy 1,000-step default that would otherwise leave the whole canary in early warmup.

**Stages, with separate from-scratch runs to avoid crossing LR schedules:** `canary48`, `pilot2000`, `study20000`, `extended80000`. The implementation deliberately rejects non-canary stages pending independent qualitative 128-token review/promotion, so the recipe lists them but cannot accidentally launch them. It does not silently resume 48-step weights for a different training schedule.

## Safety and resume correctness

The runner rejects non-Windows, changed tokenizer SHA, non-English source families, missing/changed source bytes, changed model/runtime sampler module content, changed training recipe or optimizer geometry, insufficient VRAM/disk, and competing CUDA trainers, before creating any training output. `preflight_english_facts_cuda_v1.py` now also recognizes the new training process. **No inference/trainer process is ever terminated.** The isolated Windows environment has PyTorch 2.3.1 CUDA, NumPy 1.26.4, but currently lacks Transformers; the runner therefore reads EOS ID **0** and the 8K vocab directly from the SHA-pinned original tokenizer JSON. It does not need or mutate a global Python installation. Separate standalone 128-token evaluation still depends on provisioning a compatible isolated tokenizer library before a future model-quality run.

The versioned JSON contract records the arm, complete geometry, source manifest SHA, tokenizer SHA, all optimizer/schedule parameters, and source and runner code hashes. Output is create-only under a user-selected pre-existing output directory. Explicit `--resume` requires the identical contract and verified checkpoint counters, not just a matching source name. Resumable checkpoint payloads store model, optimizer, train/validation sampler RNG, CPU and CUDA PyTorch RNG, Python/NumPy RNG, QAT flag, steps, context positions, and supervised target count. Model-only final checkpoints are separate. No legacy file or G11 model is modified.

**Current admission:** WRX80 RTX 4090 WDDM has **20,644MiB used and 3,499MiB free**, below the hard **16,384MiB free** threshold; E: remains about **41.43GiB free** above the **40GiB reserve**, T: approximately **16.39GiB free** for checkpoint storage. Trainer blocked; any canary requires fresh admission without stopping inference, N64, tape, agents, or unrelated queues. Windows CPU instantiated pinned G11 model successfully (24,654,336 params) but **no 48-step CUDA training has occurred**; no gain in factual accuracy is claimed.

## Tests and next increments

Fourteen focused pure-CPU unit tests pass, covering 48-prompt locked output protocol, full source code SHA pins, matched recipe and geometry, correct warmup, create-only semantics, changed optimizer contract failing resume, and the actual VRAM/disk blocker. Frozen SFT v4 remains at `T:\z-scratch\t64q1\data_sft_english_ef128_disjoint_v4` (252,888 training dialogues / 270,420,253 tokens, all six output file SHAs verified), **not** the contaminated previous v3. It is excluded from this matched pretraining study.

1. Bring the canonical runner/recipe to WRX80 by clean main-only fast-forward. Verify native Windows code-normalized model/sampler hashes (Windows Git uses CRLF) and run the blocked preflight/dry-run to confirm it creates no output and leaves inference intact.
2. Pin/provision a **separate isolated** tokenizer/evaluator runtime if 48x128-token generation cannot import `transformers`; never change system-wide CUDA/Python or inference.
3. On safe GPU admission, run conservative then refined canary sequentially. Capture full training/validation receipts and use the **same 48 locked full 128-token outputs** from each final model. A 48-step random-init test is only infrastructure/finite-gradient proof, not English intelligence evidence.
4. Promote to paired 2k, 20k, and only evidence-backed 80k if human-reviewed factual accuracy, coherent explanations, and instruction adherence improve. Avoid loss-only, short-sample, or 48-step winner claims.
5. In parallel, consider independent source-family heldout and fairer exact supervised-label budgets; code-content exclusions remain heuristic, semantic near-duplicates still not fully certified.

The untracked `training_material/sources/nintendo_power/` remains untouched.
