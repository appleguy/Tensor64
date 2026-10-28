# Progress — Student iterations

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

An owner-selection packet is prepared for the 16K CE-only control:
experiments/teacher_transfer_v1/lightning16k_ce_control_owner_selection_v1.md.
The recommended Lightning-derived Global-mass tokenizer is pinned by a
train-only receipt; owner selection is pending on corrected decision row
qitem-20261028122919-0f5e7b71794897a6. The Q16 trainer staging manifest still uses the old
tokenizer; no trainer-ready 16K train/validation shards or replay record were
verified. The packet pins Arch A/rank-128 and the proposed three-seed
CE+QAT configuration for selection, not launch. Existing CPU fixtures pass
for G3 FP16 packing, Q0.15 export/model parity, and RSP Q6 floor arithmetic,
but their composition through an FP16-to-Q0.15 bridge, zero/tiny-tile policy,
and full student packed-path parity remain unresolved. 4090 training
peak/runtime remain unmeasured. No GPU run started. Next: wait for the
corrected owner decision; until it is recorded, do not rebuild data or schedule
GPU work. After approval, materialize replay data, qualify the packed
arithmetic, and profile one 4090 before any full seed. Preserve UNCLEAN /
owner-accepted residual risk.

## Outcomes

- HOST / ANALYTIC: reconciled the older CE-control draft with current
  tokenizer, Q16 membership, trainer, evaluation and Tick records. The new
  packet identifies Global-mass as the recommendation rather than an
  owner-selected tokenizer, records the old-tokenizer staging mismatch, and
  states the exact bounded preparation required before training. The packet
  includes an analytic AdamW state floor but leaves full 4090 peak and
  training time unmeasured. No GPU run or test was performed. Evidence:
  experiments/teacher_transfer_v1/lightning16k_ce_control_owner_selection_v1.md.
- HOST CPU: the existing `test_export_fixed_scales_v1` (5 tests),
  `test_sol5_fixed_product_v1` (7 tests), and
  `test_export_real_G3_group_int4_v1` (5 tests) passed in the NVM training
  CPU environment with nice 10 and four thread limits. They establish the
  separate exporter, G3 byte-layout, and fixed-point arithmetic components,
  not an integrated FP16-to-Q0.15 student packed-path check. The system Python
  attempt failed before collection because PyTorch is absent there; no package
  was installed. No GPU/MPS was used. Evidence: the named test files and the
  QAT readiness section of the owner-selection packet.
