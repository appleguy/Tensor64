# Optimizer pilot CPU phase receipt (2026-10-20)

**Scope:** CPU-only integration and package checks. No GPU training or quality/performance claim was made. The GPU A1/A2/B arms remain deferred to the Lead.

## Upstream-first findings

Checked 2026-10-20 in the designated WRX80 venv `T:\z-scratch\t64q1\torch_upgrade_20261020\venv` (`torch 2.14.1+cu126`). `torch.optim.Muon` exists with signature `(params, lr=0.001, weight_decay=0.1, momentum=0.95, nesterov=True, ns_coefficients=(3.4445, -4.775, 2.0315), eps=1e-7, ns_steps=5, adjust_lr_fn=None)`. `adjust_lr_fn="match_rms_adamw"` is supported; PyTorch documents its scale as `lr * 0.2 * sqrt(max(rows, cols))`. Extra group key `lr_mult` was accepted and preserved by Muon; one-step updates were finite with both fp32 and bf16 parameters. This avoids vendoring Muon or installing a new dependency.

The official NorMuon source is [zichongli5/NorMuon](https://github.com/zichongli5/NorMuon/tree/c6989a8354730695d9f5a9faa6c55eeb24865209), pinned for this pilot to commit `c6989a8354730695d9f5a9faa6c55eeb24865209` (HEAD checked 2026-10-20), [MIT licensed](https://github.com/zichongli5/NorMuon/blob/c6989a8354730695d9f5a9faa6c55eeb24865209/LICENSE). Its README and `normuon.py::normuon_update` specify a per-row second moment over the orthogonalized update, followed by rescaling to preserve its pre-normalized norm. The short single-device implementation in the patch follows [the pinned upstream update routine](https://github.com/zichongli5/NorMuon/blob/c6989a8354730695d9f5a9faa6c55eeb24865209/normuon.py): momentum 0.95, beta2 0.95, Nesterov, five quintic Newton–Schulz iterations, and the same `0.2*sqrt(max(shape))` RMS-matching factor. The upstream [Modded-NanoGPT NorMuon record/PR](https://github.com/KellerJordan/modded-nanogpt/pull/144) and [paper](https://arxiv.org/abs/2510.05491) are the evidence trail used by the pre-registration.

Rejected options: a vendored Muon implementation was unnecessary because the supported PyTorch implementation fits the group scheme and both tested dtypes; installing the full NorMuon package was unnecessary for this pilot because its official implementation is PyTorch-only and the small update routine can be carried directly in the trainer patch with a pinned source/license. This is a pilot implementation, not a claim of independent validation against all upstream distributed paths.

## Patch and grouping

Incremental patch [2026-10-20_optimizer_flag_v1.patch](2026-10-20_optimizer_flag_v1.patch) applies after [the torch.compile trainer patch](2026-10-20_torch_compile_trainer_flag_v1.patch) to commit `2690c6316a9ba170915ef2b4dde0ab8223aba000`. It adds `--optimizer {adamw,muon,normuon}` (default `adamw`) and `--muon-lr-mult FLOAT` (default `1.0`). The AdamW default keeps the original optimizer construction and step path intact. Hybrid mode routes exactly the 2-D tensors in `param_groups().decay` to Muon/NorMuon; non-2-D tensors from that decay bucket (including allocated 3-D expert weights when MoE is off) remain AdamW with the existing decay. Existing no-decay and Engram groups stay AdamW, including Engram `lr_mult=5`.

The optimizer bundle exposes `param_groups`, `zero_grad`, `step`, `state_dict`, and `load_state_dict`; the schedule still updates each group's `lr * lr_mult`, and training retains one optimizer update after all accumulated microbatches. Matrix options: `match_rms_adamw`, decoupled weight decay from `--weight-decay`, Nesterov, momentum 0.95, five NS steps. The split accounts for 3-D expert tensors that the existing generic decay bucket also contains; Muon itself rejects non-2-D tensors.

Tiny CPU model partition table (the 32-wide smoke architecture; production startup prints actual counts):

| optimizer group | parameters | tensors |
|---|---:|---:|
| Muon-family 2-D decay | 10,240 | 8 |
| AdamW remaining decay (3-D experts) | 1,179,648 | 2 |
| AdamW no-decay | 1,152 | 5 |
| AdamW Engram | 0 | 0 |
| **Muon-family total** | **10,240** | **8** |
| **AdamW total** | **1,180,800** | **7** |
| **All parameters** | **1,191,040** | **15** |

Every model parameter was covered once. The 3-D weights are present in this tiny config even with `use_moe=false`; they cannot be passed to Muon and therefore remain in AdamW's decay group.

## CPU checks

All runs below used the specified venv, `CUDA_VISIBLE_DEVICES=""`, four PyTorch threads, and BelowNormal process priority.

- PyTorch API/dtype/group check: **4/4 passed** (API present/signature, `lr_mult` acceptance, fp32 step, bf16 step).
- AdamW compatibility: **5-step loss trace and final parameter SHA-256 exactly matched** the compile-patch-only trainer baseline. Hash: `1012f31cdaad07f1a8a060b30420aefc214eab9df58376dd31c5dc60291f0ae3`.
- Hybrid partition and training smoke: **3/3 passed** (all params exactly once; Muon loss 0.62235 → 0.55407 in 30 steps; NorMuon 0.62235 → 0.55498 in 30 steps).
- Serialized checkpoint/resume: **2/2 passed**, Muon and NorMuon each reproduced the next-step loss and update after a `torch.save`/`torch.load` round-trip.
- QAT toggle/state validity: **1/1 passed** (enable QAT at step boundary, update, save/load both optimizer states).
- Orthogonalization sanity: **2/2 passed**. Seeded 512×1024 Muon update singular values were 4.3626–7.2794 inside the stated 4–8 band; NorMuon row-RMS max/min ratio was 1.0000004.
- Launcher: **3/3 dry-run scenarios passed** (A1 three arms; A1 edge extension; B ten arms from mock completed A1/A2 results). All B argv included `--compile model`; metadata paths were under `...\optimizer_pilot_20261020\launcher\`, outside trainer save dirs.
- Post-run summarizer: **1/1 dry-run passed** on the existing `longq_W5P_X0_ctrl_L255recipe_50m_20261013` run. It read final train loss 3.8091, median tok/s 171,527 for logged steps 100–350, peak 8.81 GB, non-finite count 0, and the grad-norm series. That historical run has no `val_rescore_v1.json`, so the summary correctly left fixed-val NLL null and printed the exact 1024-sequence rescore command; output went to the optimizer-pilot launcher metadata directory.
- CPU `torch.compile(model)` probe: **unsupported in this venv**; Inductor stopped with `InvalidCxxCompiler: Compiler: cl is not found` after 7.5 seconds. No install/admin changes were made; the compile probe was not retried.
- Incremental patch applied cleanly to the compile-patch baseline and passed `py_compile`.

## Arm and post-run artifacts

- [Arm manifest](2026-10-20_optimizer_pilot_arms_v1.json) records the fixed A1/A2/B recipe and selection rules.
- [Dry-run launcher](../../scripts/optimizer_pilot_dryrun.py) emits argv and SHA-256, never starts training, and describes the required <5% GPU utilization for two minutes gate before each future arm. It uses unique trainer save dirs and places command metadata outside them.
- [Post-run summarizer](../../scripts/optimizer_pilot_postrun.py) writes final train loss, `val_rescore_v1` metrics, median steady tok/s, peak GB when present, non-finite count, and grad-norm series to the launcher metadata root. Its rescore command pins val seed 1996 and n=1024.

## Provenance

Patch SHA-256 (`zhash`): `3cfd34acae10fcb2fabc63e3484b59a3e1d7fc87d8c9e60e985e487d4acd4a3e`. Implementation commit: `4d94e7d9919211775f3e48e7ddd79fe27d6b6943`. This receipt is the following documentation commit.
