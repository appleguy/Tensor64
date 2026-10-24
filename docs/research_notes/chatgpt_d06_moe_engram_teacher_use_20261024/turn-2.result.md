# Review and extension: Engram/MoE teacher-use v1 → E0 gradient gate

**Verdict:** The v1 conclusion still stands: neither an Engram nor MoE teacher is required to train those student components. Its ranked E1–E8 experiments are **not ready for preregistration unchanged**. The most valuable missing step is **E0, a teacher-free gradient-path validity gate**, before costly cache construction or architecture comparisons.

## Mistakes and gaps found

1. **Top-1 MoE router task-gradient was overlooked.** `experiments/t64_quality/t64cs_hybrid.py:478–490` normalizes the selected probability to 1 when `top_k=1` and default `moe_top1_raw_gate=False`, making ordinary task-loss gradient to the discrete router essentially zero. This is **already measured on CPU** in `docs/research_notes/2026-10-20_w5_moe_fault_diagnosis_v1.md` (CE-only router gradients 7.6e−11/current and 3.6e−11/prev-token). The model has explicit `raw_gate` and straight-through `st_gate` alternatives, but defaults remain legacy. A MoE teacher cannot fix a severed task-gradient path without a separate router loss.
2. **Engram cold start was omitted.** `experiments/t64_quality/engram_v2.py:151–185` initializes `v_proj=0`, so `x'=x+gate·v_proj(E)` is identity and the **first-step Engram table and key-projection gradients are zero**. The value projection can receive a nonzero gradient, unlocking table gradients in later steps. This is intentional, not an established failure, but requires early-step gradient and quantization telemetry.
3. **E1's architecture attribution was too strong.** An Engram-off versus Engram-on × CE/KD interaction does *not* uniquely identify memory effects; the Engram-on model adds a large sparse parameter bank, different optimization and inference cost. The clean near-term causal comparison is **same Engram-on geometry, KD versus CE**, with shared initialization and source bytes. For a mechanism claim add a separately parameter/cost-matched non-Engram control.
4. **E2 was not a direct table initializer.** Plain n-gram counts or teacher logits cannot directly initialize 64-dimensional head-specific lookup rows. A learned projector/auxiliary loss needs **its own pretraining budget**, a matched counts-only control, and a train-only data split. Define aggregates per **(order, head, row)**, not one target per n-gram or one global bucket.
5. **Teacher projection remains an unsatisfied correctness gate.** Teacher-token gold log-probability is not generally the probability of a student token's byte-string event. Native top-k plus one tail scalar cannot identify many-to-one student-token probabilities, nor unmatched byte boundaries. Before E1, implement a verified full-support/byte-event projection or mask positions and label the loss approximate; exclude non-shared special tokens, measure discarded mass separately from tail, and verify canonical prefix/left-context identity.
6. **Costs and performance were overconfident.** The E2/E3 aggregation estimate of 0.1–0.6 GPU-h was unsupported; a naive 50M×32 scatter alone implies up to **1.6B additions**, excluding full-support projection. Replace this duration with **UNKNOWN until benchmarked**. Zero incremental ms from training-only KD means *fixed exported shapes*, not guaranteed identical physical wall-time after routing decisions change.

**Arithmetic check:** Engram v2 has four 98,317-row bigram heads and four 163,841-row trigram heads, each 64-D: **1,048,632 rows; 67,112,448 table parameters; 35,653,488 INT4+scale bytes**. For 50M student positions, eight fetches/position give 400M row accesses, **381.45 average visits/row only under a fictitious uniform model**. Collision-heavy, rare and never-addressed rows require a train-only hash census. The old report's 41.6M teacher-position cache and 7.99 GB top-32 payload arithmetic are correct **only for that historical scenario**, not yet Q16.

**Literature spot check:** DeepSeek Engram ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372)), tokenizer-agnostic Engram ([2607.29065](https://arxiv.org/abs/2607.29065)), two-bit n-gram memory ([2610.21810](https://arxiv.org/abs/2610.21810)), and the 2026 [AAAI MoE-balanced KD paper](https://ojs.aaai.org/index.php/AAAI/article/view/39543) are genuine. They provide *motivation*, not evidence that the Tensor64 router/table gradients or Q16 projection work.

## Next valuable step: E0 preregistration (drafted, not executed)

**Purpose:** determine whether E1–E8 can actually measure knowledge transfer, independently of teacher choice. Run only under the normal resource/owner gates; the distillation pause remains in force.

| Subsystem | Paired frozen CPU fixture | Mechanistic pass condition |
|---|---|---|
| **MoE router** | Same seed/weights, top-1 legacy normalized gate vs `raw_gate=True, st_gate=True` vs `raw_gate=True, st_gate=False`; task CE alone, auxiliary balance/z separately; `current` route first, then `prev_token` as a separate block. | Legacy task router gradient ≈0; ST/raw produce finite, reproducible nonzero task gradient. ST matches legacy *forward* under the same weights; raw is **not** forward-equivalent. Record route choices, expert drops, load and gradient norms. |
| **Engram v2** | Explicit orders 2/3, four heads/order, QAT precision and hash seed pinned; read gradients at initialization and after 1 and 5 optimizer steps using same training-only bytes. | Step 0: `v_proj` normally receives gradient; table/`k_proj` ≈0. Subsequently table and key projection receive nonzero gradient on addressed rows; hash/output parity survives QAT. |
| **Combined student** | Explicit `EngramV2` plus valid MoE top-1 mode; use synthetic normalized target probabilities only to smoke-test KL autodiff, never for student-quality claims. | Finite CE and KL gradient paths reach the intended modules, no hidden objective-mask or left-context mismatch, preserved fixed-shape export semantics. |

E0 needs **zero teacher-cache GPU-hours**; the analysis/fixture draft was written without running any new tests. Only once E0 passes should t64-codesign turn **E1 (Engram-on KD vs CE)** and **E2 (random vs counts-prior vs teacher-prior, budget-matched)** into active preregistration rows. Treat legacy top-1 MoE failure runs as confounded by the known router defect, not as negative teacher-transfer evidence. E4–E8 remain conditional. A nonzero router gradient alone is necessary but insufficient: discrete expert assignment must still improve on held-out text and pass N64 streaming constraints.

## Artifacts and next open work

- Full technical draft: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-153031-ab1f/turn-2.gradient_gate_draft.md` (source paths, gradient derivations, CPU fixture design, E1–E8 amendments, budget and evidence taxonomy).
- This result: `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-153031-ab1f/turn-2.result.md` (atomically renamed from `.tmp`).
- No repository files touched, no commits, no new tests, no training, no GPU, and no private dataset reads.

**Next remaining:** execute a bounded CPU-only E0 fixture when permitted, freeze Q16 byte-projection/hash tests, and resolve the production MoE top-1 routing mode before interpreting any KD-versus-CE result.

STATUS: CONTINUE
