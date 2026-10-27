# Progress — Evaluation integrity

> Current state and retained outcomes for this slice. In-process steps belong
> in the working agent's todo tool. For current acceptance under the selected
> proof policy, run `rig proof show <slice>`; this log is not a second checklist.
> See the `mission-slice-sop` skill and the conventions SSOT
> (`docs/reference/sdlc-conventions.md` in the OpenRig source repository,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Current state

The Q16 Lightning-tokenized disjointness/leakage receipt is present and the t64-reviewer rerun reproduced its target-token decode checks, lexical match counts, and keyed-HMAC sidecar SHA. This is reproduction evidence only: the leakage hold remains OPEN and every teacher comparison remains UNCLEAN. The 178 legacy General-root train hits and four validation hits still lack a crosswalk to current Q16; the 11 exact locked-item documents and 287 containment-plus-answer train candidates still need item-level disposition. No final confirmation or lockbox membership manifests were supplied, and MinHash over pretraining windows, semantic/source-family overlap, and SFT all-turn overlap remain untested. Next: obtain the final membership manifests, resolve the legacy-hit mapping and flagged-item dispositions, then rerun the selected screen before freezing or reporting any score.

## Outcomes

- `HOST` lexical evidence: `docs/research_notes/t64-training/lightning16k_disjointness_receipt_v1.md` records the Q16 train/selection identities, Lightning re-encode, M1 exact and 13-word subspan counts, M3 review candidates, and the separate 178+4 General-root findings. `missions/lightning-teacher-match/slices/04-eval-integrity/proof/qa-disjointness-rerun-reproduces.md` records the independent reviewer match to the per-item counts and HMAC sidecar SHA. The attached proof is a rerun-only PASS, not a clearance or freeze verdict.
