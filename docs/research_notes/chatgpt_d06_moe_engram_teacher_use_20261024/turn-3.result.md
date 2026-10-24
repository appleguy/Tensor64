# Turn 3: E0 source audit and ready-to-run CPU fixture draft

**Result:** Further reviewed the previous E0 proposal against the actual Tensor64 model/trainer source. The central recommendation survives, but the old proposal was **underspecified**: it needed exact configuration, gradient-variant, and parity controls before declaring the Engram/MoE mechanism ready for KD.

## Corrections and gaps

1. **Critical Engram configuration:** the true v2 module is instantiated with **`use_engram=False` AND `engram_v2={...}`**, not `use_engram=True`. The latter is the legacy module or triggers the v2 assertion. Source: `experiments/t64_quality/t64cs_hybrid.py` constructor.
2. **Cold-start gradients:** the hybrid model explicitly re-zeroes Engram v2's `v_proj` *after* generic initialization. Table and key-projector task gradients at optimizer step 0 should be zero, with `v_proj` normally nonzero; test recovery after updates, not “all gradients nonzero at step 0.” Source: `engram_v2.py`, `t64cs_hybrid.py`.
3. **Top-1 router variants:** legacy `p/p` has effectively zero task gradient; raw `p` changes forward scale; straight-through `p/p.detach()` preserves the forward weight 1 but supplies a surrogate gradient. **`moe_top1_st_gate=True` alone is ineffective** without `moe_top1_raw_gate=True`. This is the highest-risk avoidable flaw in an MoE KD preregistration. Source: `t64cs_hybrid.py::_route`, historical W5 CPU diagnosis.
4. **Auxiliary-loss confound:** `train_t64cs.py` adds balance/z auxiliary loss with default coefficient 0.01. Inspect CE-only and KL-only router gradients **separately** from auxiliary-only gradients; nonzero total gradient is insufficient.
5. **Projection/default mismatch:** trainer currently defaults `--kd-semantics global`, while the revised cross-tokenizer plan needs explicitly frozen per-position masking. The synthetic CPU KL test validates autograd only, **not** valid teacher probabilities, Q16 projection or loss weighting.
6. **Scope and arithmetic:** production Engram v2 has 67,112,448 coordinates and 35,653,488 INT4+scale bytes. The draft deliberately uses **12,256 coordinates** to avoid resource-heavy CPU allocations. Its export hash comparison is **Python-to-Python**, not compiled-C or physical-N64 parity.

## Next most valuable increment delivered

- **Full analysis/preregistration contract:** `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-153031-ab1f/turn-3.e0_readiness_contract.md`, covering stages E0-P/E/C/H/Q, pass/fail/inconclusive rules, hard config invariants, and the later E1 causal comparison.
- **279-line CPU fixture draft:** `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-153031-ab1f/turn-3.e0_cpu_fixture_DRAFT.py`; deterministic seeds 1996/1997/1998, legacy/raw/ST/ineffective-ST arms, separate CE/aux gradients, Engram cold start through optimizer updates, fake-soft-target KL wiring, tiny hash-oracle comparison, and task-local-only future receipts.
- **Validation performed:** Python AST parse **PASS** on the draft, **no fixture invocation**, no GPU or teacher use. No new quality or timing measurement is claimed.

**Open:** execute/harden the CPU fixture under the resource policy, capture real route-ID/drop telemetry, verify compiled-C hash parity and Q16 student-token probability projection, then perform admitted production-shaped gradient/QAT checks before E1–E8. No repository file was modified, staged or committed. Distillation remains paused.

STATUS: CONTINUE
