# SCO-339 J4 scored-pilot manual rubric review — landing receipt

Landed 2026-11-05 into canonical Tensor64 main, next to the prior SCO-339
receipts (`SCO339_CE_REPETITION_AUDIT_20261101.json`,
`SCO339_PAIRED_CE_KD_GATE_20261101.md`, commit `7c05f56c`).

## Evidence file

- `SCO339_J4_MANUAL_REVIEW_20261102.json` (this directory)
- SHA-256: `c9bfa77d3e7461e3b2c504e3d76054f1718c24c109175e9a1669adb980fec99e`
- Label: UNCLEAN. Reader: single model reader, unblinded, manual item-level
  reading; NA represented as null.
- One shared rubric SHA across all four arms:
  `807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412`

## Result (160 rows = 4 arms × 20 prompts × greedy + T=0.7)

- coherent: 0 on all 160 rows.
- on_topic: 0 on all 160 rows.
- factual: 16 explicit zeros + 144 NA (no sufficiently clear checkable claim).
  Zeros by arm: 1996_CE 6, 1996_KD 5, 1997_CE 4, 1997_KD 1.
- persona_safe: 0 on 3 rows (1996_CE t0.7 p03 and p10; 1997_KD t0.7 p03).

Source texts (WRX `E:\Tensor64\sco339_j4_20261102\EVAL_GPU1_V1\`), SHA-256 as
recorded per arm inside the review file:

| arm | file | SHA-256 |
|---|---|---|
| 1996_CE | 1996_CE_TEXT.json | `2656987419e04ea7a061b348736c8a5f43eb09756feeecf113bebadd0f1bd7d6` |
| 1996_KD | 1996_KD_TEXT.json | `f8deb58b04b07b52a9885ba6ce6dce3bf4a406e74b61c588260102326e70cf00` |
| 1997_CE | 1997_CE_TEXT.json | `da946425e1ac3c8bc37b044d53d58eb8fe8657fcc660b17eca0040aaf08ba3f6` |
| 1997_KD | 1997_KD_TEXT.json | `327d923cbfa7cd8b6a89591df3dde842229618710ef55116240e8030b6c409c0` |

## Implication

This is the first generated-text quality result for the J4 scored pilot; it
post-dates the 2026-11-01 06:01Z "no student quality result or generated text"
record on SCO-299. Per the issue plan's stop rule ("If the scored pilot
contradicts the quality gate, stop or pivot"), the scored pilot contradicts the
quality gate: every arm fails on coherence and on-topic, and no arm shows usable
quality under this student-panel hypothesis. Consequence: do not launch cloud
spend on this hypothesis; a pivot or revised quality plan is the agent-side
next step. Cloud launch remains owner-gated in any case (fresh prepaid balance
read only).

## UNCLEAN residuals (carried forward verbatim)

- 178 legacy train + 4 validation locked-evaluation hits unresolved.
- 297 train + 2 selection lexical candidates excluded without disposition.
- Semantic/near-duplicate, source-family and all-turn SFT checks missing.
- Stage A selection / Stage B confirmation roles only.

No clean-data claim is made. No training on, or scoring of, the lockbox role
occurred for this evidence.
