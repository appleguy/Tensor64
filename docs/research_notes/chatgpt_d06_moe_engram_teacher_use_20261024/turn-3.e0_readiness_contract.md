# E0b: exact readiness contract and adversarial audit of E0 (draft only)
**2026-10-24 · Lane M · no repository writes, no new training, no teacher inference, no GPU use.**

This note extends `turn-2.gradient_gate_draft.md` and the original `moe_engram_teacher_use_v1.md`. It answers the next decision before teacher caches: can a normal training loss, including a mock correctly formed soft-target loss, actually update Tensor64's intended trainable substructures in their current code paths? The paired runnable CPU **draft** is `turn-3.e0_cpu_fixture_DRAFT.py`. This note is a protocol, not a successful run.

## 1. Foundational corrections to prior answer

### A. Source permits EngramV2 only via a counterintuitive flag pair

`T64CSHybrid.__init__`, `experiments/t64_quality/t64cs_hybrid.py` around lines 402–411:

```python
self.engram = HashedEngram(cfg) if cfg.use_engram else None
if cfg.engram_v2 is not None:
    assert not cfg.use_engram, "engram_v2 replaces the legacy engram; set use_engram=False"
    self.engram = EngramV2(...)
```

Therefore the *new* Engram ON is `use_engram=False` **plus** a non-null `engram_v2`. In v2 experiments, treating `use_engram=False` alone as “memory OFF” silently confounds arm identification. Emit both raw config and **instantiated module class** in the fixture and final run manifests. Also note `engram_muted` is a *runtime ablation of an existing Engram checkpoint*, not an equal-training capacity-matched control.

### B. The generic parameter initialization does not invalidate v2's zero-value projector

After generic `_init_weights()`, `T64CSHybrid.__init__` invokes `self.engram.reset_parameters()` when `cfg.engram_v2 is not None`. Thus the model indeed starts with `v_proj.weight==0`; `engram_v2.py:151–185` has `y=x+g(x,E)·W_V E`. At `W_V=0`:

- `∂L/∂E=0`, `∂L/∂W_K=0` through this module, but `∂L/∂W_V` **can** be nonzero if `∂L/∂y`, gate and memory features are not degenerate.
- This first-step zero gradient is **expected**, not a failure. If after the first finite optimizer update `W_V≠0` but memory/key gradients remain zero over several diverse batches, classify a **blocked learning path**. Do not insist each single stochastic batch activates all rows.
- The learning-rate multiplier for Engram cannot create a gradient where one does not exist.

### C. Top-1 normalized gate, ST gate and raw gate are three different objectives

`T64CSHybrid._route`, approximately lines 478–490:

```python
p = softmax(router_logits).topk(1).values
w_legacy = p/p     # forwards as 1, task derivative zero
w_raw = p           # forwards as p, task derivative ∇p
w_ST = p/p.detach() # forwards as 1, surrogate task derivative ∇p/p
```

With the selected expert fixed and `p=softmax(z)_i`, `∂w_ST/∂z_j = 1[j=i]−softmax(z)_j`, while `∂w_raw/∂z_j = p·(1[j=i]−softmax(z)_j)`. ST is thus stronger by `1/p` relative to raw in router-logit space, **but not unbounded from `1/p` in this top-1 setting**: the selected probability is at least `1/E` in exact arithmetic. ST forward agreement with legacy is not evidence that its backward surrogate is unbiased, learns useful routes or optimizes the hard top-1 decision. Normalizing `w` before top-1 select or measuring only auxiliary-gradient norms would hide the issue.

Crucially, `moe_top1_st_gate=True` is **ineffective unless** `moe_top1_raw_gate=True` too, because the first conditional in `_route` takes the legacy branch when raw is false. The draft includes an explicit negative arm `raw=False,st=True` to catch this setting error.

### D. Current trainer defaults matter

`train_t64cs.py` presently has `--aux-coef` default 0.01; primary training uses `loss = nll + aux_coef·aux` in CE and analogous KD forms. E0 must backward the **task loss alone** and **auxiliary alone**, otherwise a nonzero balanced-router update is incorrectly ascribed to teacher or CE. Its KD adapter's `--kd-semantics` defaults to `global`, not `per-position`; the replacement proposal recommends per-position masking, and a new KD prereg must **explicitly override** the CLI default and separately test its algebra. The trainer's `--arch` JSON permits flags but mere existence of flags does not mean the run enables them.

The record-only `--kd-record` and cache paths may be tokenizer-specific; E0's synthetic targets test **autograd plumbing only**, never cross-tokenizer probability correctness.

## 2. Staged gate, evidence needed, and stop rules

| Stage | Test and controlled comparison | Reproducible objective verdict | What it does **not** prove |
|---|---|---|---|
| **E0-P** | Static: inspect config and `_route`, instantiate tiny model with `use_moe=True, use_engram=False`, test `legacy / ST / raw / ineffective-ST` under same state dict, synthetic fixed input, FP32 CPU. | **PASS** if legacy CE-only router gradient ≤1e−8, ST/raw finite and reproducibly nonzero against expert gradient, and ST logits exactly match legacy at initialization. **FAIL/INVALID** if unsupported flags, no task gradient, nonfinite, or logits differ. | No quality gain, no benefit of a teacher, no production QAT/compiled parity. |
| **E0-E** | Tiny new `EngramV2` with orders=[2,3], two heads/order, rows=[257,509], d_head=8, explicit `use_engram=False` and `engram_v2={...}`; compare with `engram_muted` at exactly matching init; check CE-only grads before/after 1 and 5 updates. | **PASS** if v_proj starts all zeros and Engram forward equals muted at step0, step0 table/key gradients are zero, v_proj gradient nonzero, then addressed memory and key grads become nonzero and finite. **INCONCLUSIVE** if degenerate fixed minibatch; rerun predeclared three seeds/input fixtures. | Does not validate production-scale row collisions, 67M-row optimization, or trained 16K behavior. |
| **E0-C** | Tiny combined model, ST gate, new EngramV2, one CE warmup; backward CE and *fake normalized soft-target KL* separately. | **PASS** if both losses give finite nonzero router/expert/table gradients over three seeds with no auxiliary contribution to either measurement. | Fake targets do not validate real teacher KD or class-/tokenizer-projection correctness. |
| **E0-H** | Compare Python training index `engram_v2_indices` against Python exporter `engram_v2_hash` on exact token IDs, sentinel and left context. | **PASS** for each (order,head,position) on the small fixture. | **Not a C-runtime or physical N64 parity test.** Later compare compiled C hash on actual production row counts and seed via exported fixtures; physical tape/SC64 untouched now. |
| **E0-Q** | Later optional CPU INT4-QAT smoke and 4090 admission test at production size and training config. | **PASS** if finite, equal selected rows/routes under declared numerical tolerances and nonzero post-warmup gradients; per-head hash/prefetch before costly KD. | No inferred GPU rate or N64 throughput until measured. |

**Pre-registered seed blocks:** 1996, 1997, 1998. Fixed `B=2, S=16, V=64, d=32`, one physical layer and two loops, four top-1 experts, `capacity_factor=16` specifically to make overflow impossible in these CPU mechanics; do **not** call the high capacity a production recommendation. Loss and gradient norms per group, finite flags, optimizer steps, exact selected route parity (as instrumentation allows), expert-drop fraction, and input/output hashes are required. The draft records all but actual expert indices/drops from the real forward: current code exposes them through optional telemetry, so a future hardened fixture should hook the forward or enable telemetry to capture and assert no drops before elevating E0-P beyond smoke evidence.

**Disjointness:** synthetic `x,y,left` contain no training documents, private data or teacher outputs. Future real KD scoring uses a different manifest and requires exact teacher-native byte-prefix verification. Never attribute an E0 fake-softmax improvement to student teacher transfer.

**Production-sized follow-up is still obligatory:** scale E0 to the approved candidate Q16/8×512 top-1 and its actual routing mode; inspect gradients under first QAT-enabled steps, the real capacity and streaming placement. A tiny script can reject broken mechanisms cheaply, **not certify** their production training or physical device feasibility.

## 3. Readiness criteria for the next experiment (E1, not E8)

Once the CPU E0 pass is independently observed and an owner-approved, resource-admitted production-sized check passes:

- **Primary causal contrast:** EngramV2-on CDB3 + CE-only vs the **identically instantiated and initialized** EngramV2-on CDB3 + valid projected teacher KD, with same optimizer, per-position masks, random seeds, examples and training bytes; there is no privileged Qwen9B control. The Engram-on geometry remains fixed, so any BPB gain is due to the KD treatment *within this architecture*, not automatically “because of Engram”.
- **Architecture-specific KD interaction:** add Engram-off matched CE/KD pair, but interpret difference-in-differences as architecture interaction, not identified table mechanism. If a mechanism-specific table claim is needed, include a fixed-parameter-count or active-compute matching design without an Engram lookup, and budget it separately rather than squeezing it into E1.
- **End-to-end target:** held-out **bits per UTF-8 byte**, source-document-blocked uncertainty and paired random seeds. A planning threshold is ΔBPB ≤−0.010 absolute on a truly untouched confirmation set with multiplicity correction and no ≥3pp decline on objective English dialog tasks; interaction threshold ≤−0.005 BPB is exploratory until calibrated to seed variance. No claims from one seed, 48 teacher windows, unmeasured Q16 cache coverage or ineligible teacher alignment.
- **Teacher-only cache:** teacher-native topK is for audit/reprojection *subject to missing mass*, not a guarantee of valid student-token KL. Freeze teacher checkpoint SHA, canonical byte context, teacher/student tokenizers and special map, exact student token boundary/position mask, discarded-special mass and projected complement before reuse. Recompute *student* alignment count for Q16, not the historical 0.832 ratio.
- **Hardware feasibility:** unchanged exported Engram table contents have nominal 0 extra bytes/compute for a fixed shape, but another tokenizer/head or trained expert routing can change the actual schedule. Distinguish 950.99ms/token CDB3 real Engram physical receipt from the distinct simulated factorized 16K G5 geometry. No N64 claim from E0 CPU gradients.

## 4. Resource economics and remaining uncertainty

**DRAFT-ONLY** script uses `2 × (257+509) × 8 = 12,256` memory coordinates, not the production 67,112,448. This is deliberate: CPU E0 mechanics should not allocate ~268MB of table weights plus optimizer, gradients and deep-copied controls before checking a simple gradient invariant. It consumes **zero teacher GPU-hours** and requires no teacher cache. A source parse check does not establish that the script's PyTorch dependencies or all assertions pass. There are no new measured GPU-hour or N64 performance numbers in this continuation.

The source itself confirms 4 production heads/order, dimensions 64 and row counts [98,317,163,841] in the v2 audit/export. The later production gate needs full geometry; its memory cost is not reflected by the tiny fixture. Router and Engram variants change optimizer dynamics and may incur different training throughput, so v1's specific GPU-hour estimates cannot be promoted without an admitted measurement.

**Main failure possibilities not handled by a gradient norm alone:** gradients can be nonzero but point in unhelpful directions; top-1 expert assignment is piecewise constant; balancing losses encourage uniform routing even if each expert's specialization is poor; recurrent `prev_token` uses detached earlier passes, so gradients to the earlier routing source may be absent by design; high-capacity synthetic dispatch hides expert drops; Engram values may update only hot rows; table quantization and projection can erase small learning signals; KD cache may be misaligned or underprojected. E0 is a *necessary mechanism check*, not an overall scientific winner.

## 5. Handoff for t64-codesign / t64-training

t64-codesign can import the CPU fixture **draft** from the task directory after review, but must not take the presence of a runnable file as a PASS. The future operator should first rerun existing `experiments/t64_quality/test_moe_top1_router_grad_v1.py`, then E0 with source hash/version pinned, compare receipt gradients and run a new production-sized Q16-specific pilot once GPUs are admitted and distillation unpaused. Keep 4-vs-8, current-vs-prev_token and raw-vs-ST comparisons separate. t64-training then freezes the corrected router and Engram type for matched CE-versus-KD replay. wrx-lead times teacher-native full support/projection independently. No source edits, downloads, or resource usage are authorized by this document.

**Artifact inventory:** `turn-3.e0_cpu_fixture_DRAFT.py` (279-line runnable *draft*, AST parse only), this `turn-3.e0_readiness_contract.md`, and the short `turn-3.result.md` final report. No changes to any repository, no commits. Distillation remains paused.

**Open:** execute the CPU fixture under authorization, harden route-ID/drop telemetry, compare compiled C hash parity, confirm Q16 KD probability projection/CE mask, and conduct admitted production-scale end-to-end readiness checks. The E1 causal test can start only after those prerequisites.
