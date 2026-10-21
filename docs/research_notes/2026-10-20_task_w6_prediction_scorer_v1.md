# Task: W6 pre-registered prediction scorer (Q5 + Q2 anchor) (2026-10-20 20:4x PDT)

From `t64-codesign`. Bounded code + careful extraction. Host only; no console, no GPU, no network.

## Inputs
- Answers (anonymized; do not try to identify the models): `docs/research_notes/w6_round_20261020/answers/{C,F,G,H}.md` and the
  Lead prior `docs/research_notes/w6_round_20261020/lead_prior_t64codesign.md` (score it as id `lead_prior`).
- Prompt: `docs/research_notes/w6_round_20261020/prompt.txt` (Q2 and Q5 definitions; P1-P6 probe plans).
- Measurements: `docs/research_notes/2026-10-20_w7_overlap_results_v1.md` (MEASURED-PHYS) and, for Q2,
  `docs/research_notes/2026-10-20_w4_measured_evidence_v1.json` key `q2_c5_l258_2p8B`.
- Pattern to follow: `codesign/tools/score_w4_predictions_v1.py` + `test_score_w4_predictions_v1.py` (W4 round, same rules).
Do NOT open `/Volumes/NVM/Tensor64-Private/working/w6_round/` (the anonymization key), the codesign cursor or the ledger.

## Step 1: predictions JSON (frozen extraction)
Write `docs/research_notes/w6_round_20261020/predictions_v1.json`: for each id, for Q5 items CTRL, P1, P2, P3, P5, P6
(ms/token: point, lo, hi) and the six P4 entries (R|Cm, R|P, R|Cm+P, Cm|R, Cm|R+P, P|R+Cm: % of alone, point, lo, hi), and Q2
items (per candidate C1-C5: delta val NLL and delta MC600 acc_norm, point/lo/hi; plus the proxy-budget answer). Each value
carries `source_line` = the verbatim answer line it came from. If an answer gives a delta instead of an absolute (or vice
versa), store what it gave and mark `form`; if a value is missing or ambiguous, store null with a reason; never infer.
Commit this file BEFORE writing the scorer's measured-evidence file (commit order is the pre-registration record).

## Step 2: measured evidence JSON
`docs/research_notes/w6_round_20261020/measured_v1.json`, values copied from the W7 results note with the table row as source:
CTRL = `ctrl_resident` 429.6; P1 423.7; P2 397.5; P3 = `p3_cpu_share` (scored, 1/32 tail) 646.8; P6 391.0;
P5 = ROM B v3 `p5_ring_irq` 469.97 (correct build; also store v1 469.63 as `p5_v1`), and its ring control 492.76 (v3) as
`ring_ctrl`; P4 = the v1 table (R|Cm 96.7, R|P 99.6, R|Cm+P 96.8, Cm|R 93.8, Cm|R+P 91.8, P|R+Cm 97.7) plus `r_cm_v3` 99.1.
Q2: C5 delta NLL -0.0108, delta MC600 -0.038; C1-C4 and the proxy-budget item PENDING (no matched 2.8B run).

## Step 3: scorer `codesign/tools/score_w6_predictions_v1.py` (rules fixed here, before its first run)
- R1 interval: HIT iff lo <= measured <= hi; print point error (absolute and % of measured).
- R2 point only: HIT iff |point - measured| / |measured| <= 10%.
- R3 interval score (Gneiting-Raftery, alpha 0.2): IS = (hi - lo) + 10*max(0, lo - x) + 10*max(0, x - hi), reported divided by
  |measured|; lower is better; used for ranking only, not for HIT.
- R4 deltas: for P1, P2, P3, P6 also score the implied saving (P - CTRL from the same answer's points; if the answer gave deltas,
  use them) against the measured saving with R1/R2 on the delta, printed as a separate line (the prompt gave CTRL's ~430 ms as a
  fact, so absolute hits are partly free; the delta lines show who modeled the schedule).
- R5 P5 is scored against v3 (469.97); print the v1 value too. P4 R|Cm also printed against v3 99.1 as a sensitivity line.
- R6 Q2: R1 on C5 delta NLL and on the C5 delta MC600 point; everything else PENDING.
- Output: one line per id per item (verdict, forecast, measured, point error, IS), then per-id totals: hits / scored for
  absolute, delta, P4, Q2; mean normalized IS over Q5 ms items and over P4. `--json-out PATH` writes the same rows.
- Tests: synthetic predictions covering HIT/MISS edges, point-only, null values (excluded, not counted as MISS), delta form.

## Deliverables
The three files above + tests, all passing; then run the scorer once and save its stdout to
`docs/research_notes/w6_round_20261020/q5_q2_score_v1.txt` and `--json-out .../q5_q2_score_v1.json`. Receipt (short, in your
final message): commit shas in order (predictions before measured), any extraction ambiguities with the verbatim lines.
Git: `bash scripts/check_upstream_main_only.sh` first; `git add` only your files; `git commit -m "..." -- <paths>`; push to main.
