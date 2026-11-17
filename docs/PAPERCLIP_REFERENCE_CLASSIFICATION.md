# Tensor64 Paperclip reference classification

Reference sweep: 2026-11-16. The cutover is staged only; no process or service was restarted.

## Live references moved

Operational lane-state paths in physical probe guards, the Tensor64 research checker, two operator inbox writers, and the SD-residency research brief now point to `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes`. The renderer queue guard invokes the installed CLI through `/Volumes/NVM/AI/Ops/bin/pc`; its event state remains in AI_Agent_Runtime. The lead owns the filesystem cutover and must ensure the destination lane state is populated before relying on these staged paths.

## Historical references retained

- `docs/research_notes/**`: dated research snapshots, manifests, evidence receipts and reports; Paperclip paths identify original source provenance.
- `experiments/**` and `missions/**`: experiment contracts, run receipts, reports, source manifests and handoffs; embedded paths document the original task/runtime context, not active tool configuration. The `factory_v1` NAR adapter is an isolated experiment prototype with no caller outside its own subtree; its old runner coupling is historical. `head_rank_v1/run.py` pins a retained research input, and `novel_n2_shadow_decoder/write_report.py` describes the historical artifact location. This includes the protected `experiments/g2b_sft_design/**` tree, left untouched.
- `codesign/numerics_v1/audit_b7bk12/**` and `benchmarks/n64/**/{REPORT.md,CURSOR.md}`: completed audit/probe provenance and historical run locations.
- `Markdown-Renderer/AGENT_QUEUE.md`: dated renderer repair record, not an active CLI setting.
- Any `*.before-*`, backup, generated result, log or compiler map: immutable backup/output; excluded from edits and retained as-is.

These retained references are intentional provenance, not live paths to resolve. A future new operational reference must use AI/Ops for installed tools and AI_Agent_Runtime for mutable state. No backup or historical artifact was rewritten in this pass.
