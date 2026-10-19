# Wave 25/26 fixed-set scorecard

Fixed-set validation: seed 1996, 1,024 sequences. Evaluation metrics use the matching factual-likelihood JSON and IFEval-lite receipt; EOS and median tokens use the IFEval-lite receipt's efficiency fields.

## Scorecard

| Run | plain name | val_nll_general fixed | facts NLL | MC600 | free-form | IF prompt-strict | IF instr-strict | EOS % | median tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L252 (s2028)¹ | 1B, 4-bit table 1x rows, seed 2028 | 3.1697 |  | 0.2833 | 0.6167 | 0.0500 | 0.1849 | 7.50% | 128 |
| L253 (s2027)¹ | 1B, 4-bit table 1.5x rows, seed 2027 | 3.1552 |  | 0.2867 | 0.5767 | 0.0417 | 0.1639 | 18.33% | 128 |
| L253 (s2028)¹ | 1B, 4-bit table 1.5x rows, seed 2028 | 3.1533 |  | 0.2700 | 0.6033 | 0.0583 | 0.1723 | 18.33% | 128 |
| L254 | 2.8B knowledge mix, 1.5x rows, cosine LR | 3.1139 | 0.6752 | 0.2867 | 0.6133 | 0.0667 | 0.1807 | 9.17% | 128 |
| L255 | 2.8B knowledge mix, 1.5x rows, WSD LR schedule | 3.0917 | 0.6716 | 0.3083 | 0.6267 | 0.0417 | 0.1639 | 18.33% | 128 |
| L240² | 1B, INT4 1x rows, seed 1996 (ledger reference) | 3.1766 |  |  |  |  |  |  |  |
| L252 (s2027)² | 1B, INT4 1x rows, seed 2027 (ledger reference) | 3.1709 |  |  |  |  |  |  |  |
| L241² | 1B, INT4 1.5x rows, seed 1996 (ledger reference) | 3.1575 |  |  |  |  |  |  |  |
| L247² | 2.8B knowledge mix (ledger reference) | 3.1275 |  |  |  |  |  |  |  |
| L249c² | 1B, INT4 1x rows, WSD 10% (ledger reference) | 3.1499 |  |  |  |  |  |  |  |

¹ Facts NLL is blank where the fixed-set rescore JSON has no `val_nll_facts` field.

² Reference rows contain only `val_nll_general` copied from the 2026-10-18 06:55 PDT entry in `docs/research_notes/ULTRA_DECISION_LEDGER.md`; other cells are blank.

## Paired deltas

- 1.5x minus 1x rows, seed 1996: `L241 - L240 = 3.1575 - 3.1766 = -0.0191`
- 1.5x minus 1x rows, seed 2027: `L253 - L252 = 3.1552 - 3.1709 = -0.0157`
- 1.5x minus 1x rows, seed 2028: `L253 - L252 = 3.1533 - 3.1697 = -0.0164`
- Mean ± sample SD: `-0.0171 ± 0.0018`
- `L254 - L247 = 3.1139 - 3.1275 = -0.0136`
- `L255 - L254 = 3.0917 - 3.1139 = -0.0222`

Noise reference: `0.006 = |L240 - L252 s2027|`.

## Raw JSON paths

- `L252_ev3_1b_int4_1x_cartfit_s2028`: rescore `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L252_ev3_1b_int4_1x_cartfit_s2028.json`; MC600/free-form `T:\z-scratch\t64q1\evals\longq_L252_ev3_1b_int4_1x_cartfit_s2028_factual_likelihood_v1_20261013\factual_likelihood_v1.json`; IF strict and efficiency `T:\z-scratch\t64q1\evals\longq_L252_ev3_1b_int4_1x_cartfit_s2028_ifeval_lite_v1_20261013\receipt.json`; locked 48x128 receipt `T:\z-scratch\t64q1\evals\longq_L252_ev3_1b_int4_1x_cartfit_s2028_48x128_20261013\receipt.json`.
- `L253_ev3_1b_int4_1p5x_cartmax_s2027`: rescore `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L253_ev3_1b_int4_1p5x_cartmax_s2027.json`; MC600/free-form `T:\z-scratch\t64q1\evals\longq_L253_ev3_1b_int4_1p5x_cartmax_s2027_factual_likelihood_v1_20261013\factual_likelihood_v1.json`; IF strict and efficiency `T:\z-scratch\t64q1\evals\longq_L253_ev3_1b_int4_1p5x_cartmax_s2027_ifeval_lite_v1_20261013\receipt.json`; locked 48x128 receipt `T:\z-scratch\t64q1\evals\longq_L253_ev3_1b_int4_1p5x_cartmax_s2027_48x128_20261013\receipt.json`.
- `L253_ev3_1b_int4_1p5x_cartmax_s2028`: rescore `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L253_ev3_1b_int4_1p5x_cartmax_s2028.json`; MC600/free-form `T:\z-scratch\t64q1\evals\longq_L253_ev3_1b_int4_1p5x_cartmax_s2028_factual_likelihood_v1_20261013\factual_likelihood_v1.json`; IF strict and efficiency `T:\z-scratch\t64q1\evals\longq_L253_ev3_1b_int4_1p5x_cartmax_s2028_ifeval_lite_v1_20261013\receipt.json`; locked 48x128 receipt `T:\z-scratch\t64q1\evals\longq_L253_ev3_1b_int4_1p5x_cartmax_s2028_48x128_20261013\receipt.json`.
- `L254_ev3_2p8b_knowledge_int4_1p5x`: rescore `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L254_ev3_2p8b_knowledge_int4_1p5x.json`; MC600/free-form `T:\z-scratch\t64q1\evals\longq_L254_ev3_2p8b_knowledge_int4_1p5x_factual_likelihood_v1_20261013\factual_likelihood_v1.json`; IF strict and efficiency `T:\z-scratch\t64q1\evals\longq_L254_ev3_2p8b_knowledge_int4_1p5x_ifeval_lite_v1_20261013\receipt.json`; locked 48x128 receipt `T:\z-scratch\t64q1\evals\longq_L254_ev3_2p8b_knowledge_int4_1p5x_48x128_20261013\receipt.json`.
- `L255_ev3_2p8b_knowledge_int4_1p5x_wsd`: rescore `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L255_ev3_2p8b_knowledge_int4_1p5x_wsd.json`; MC600/free-form `T:\z-scratch\t64q1\evals\longq_L255_ev3_2p8b_knowledge_int4_1p5x_wsd_factual_likelihood_v1_20261013\factual_likelihood_v1.json`; IF strict and efficiency `T:\z-scratch\t64q1\evals\longq_L255_ev3_2p8b_knowledge_int4_1p5x_wsd_ifeval_lite_v1_20261013\receipt.json`; locked 48x128 receipt `T:\z-scratch\t64q1\evals\longq_L255_ev3_2p8b_knowledge_int4_1p5x_wsd_48x128_20261013\receipt.json`.

Reference NLL source: `docs/research_notes/ULTRA_DECISION_LEDGER.md`, 2026-10-18 06:55 PDT entry.

## Rescore JSON SHA-256

- `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L252_ev3_1b_int4_1x_cartfit_s2028.json`: `8c68f41f2fc9dd4e1ca8bb9aaca7cfcb77a7cfd0d2d27c957d83dd3245231899`
- `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L253_ev3_1b_int4_1p5x_cartmax_s2027.json`: `42eef3af53a53172d009ec233fd802e7e5359c9e1e776ed1aa6cac48d5301ef4`
- `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L253_ev3_1b_int4_1p5x_cartmax_s2028.json`: `0b3c84f538f319accebddc32c47bb8d4cd01c8d067ea373ea05c879bff950fc0`
- `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L254_ev3_2p8b_knowledge_int4_1p5x.json`: `5f959e1e7a115028d93c4295813880796c258b6fbdda3c18af79580524dd81e4`
- `T:\z-scratch\t64q1\rescore\fixed_val1996_n1024_wave2526_L255_ev3_2p8b_knowledge_int4_1p5x_wsd.json`: `4938cbdc261b13676f2acdf669157df2e0b9d04e949f2ff0a29ca3ce7682bed7`
