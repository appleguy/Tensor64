---
slice: OPR.99.0.1.4
candidate_sha: 950ec856c07a8e1a4375b67e17f35b8a3e028319
artifact_type: qa
verdict: PASS
money_evidence: t64-reviewer rerun reproduces receipt counts and HMAC sidecar
  SHA 33ed9a07 exactly; hold still OPEN
evidences:
  - "1"
self_check: Read the reviewer's RESULT.md and the receipt; counts and sidecar
  SHA agree line for line. Proof covers the rerun only, not clearance.
---

> **Status supersession (2026-10-29):** The hold wording below records the earlier 2026-10-27 review. The owner lifted the operational leakage hold at 06:06Z (SCO-109 interaction `781850e2`) under owner-accepted residual risk. Residual overlap findings remain unresolved; keep results UNCLEAN and held-out/locked items excluded from training.

# Slice 04, proof 1: disjointness receipt and independent rerun

Receipt: `docs/research_notes/t64-training/lightning16k_disjointness_receipt_v1.md` (commit 950ec856), author t64-training.
Independent rerun: t64-reviewer, `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/reviewer/RESULT.md` (top section), row qitem-20261027174913-ed8d0e58. Verdict: REPRODUCES.

What reproduced (HOST lexical, Mac CPU):
- 220,228 target-token decodes (219,260 train, 968 selection) matched their pinned per-document SHA.
- Counts, unique documents / items / pairs: train M1 whole-unit 11 / 10 / 15; train M1 13-word subspan 0 / 0 / 0; train M3 287 / 64 / 419; selection M1 0 / 0 / 0; selection M3 2 / 2 / 2.
- Sanitized HMAC sidecar SHA 33ed9a07c9c6fec94223e078d1db755bbed3277a52a9bc20f48da1030a136263 is a byte match to the receipt's sidecar.

Not a clearance. Leakage hold stays OPEN and the Qwen-versus-Lightning comparison stays UNCLEAN. Untested: MinHash over pretraining windows, semantic or source-family overlap, SFT all-user-turn overlap (no SFT membership set), final confirmation and lockbox membership (no manifests). The M1 and M3 rows still need disposition. The General-root 178 + 4 locked-prompt hits are a separate finding, not attributed to current Q16 membership. The Stage-A/Stage-B comparison was checked against commit 0bcfaabd but not rerun; the 968-row selection candidate is not covered by it.
