# ENGLISH_BPS_PROXY_v1: SIM×HOST English bytes/s proxy (SCO-633)

Evidence classes used below: **SIM** (Tick ms/token), **HOST** (tokenizer token and byte
counts), **ANALYTIC** (arithmetic on SIM and HOST), **SIM×HOST proxy** (their quotient).
Every number in the tables is one of those four and is labelled by column or table title.

## 0. Verdict

The proxy is `visible English bytes/s ≈ (assistant bytes/token) ÷ (SIM seconds per token)`.
It ranks 7 tokenizer candidates (native8K, 12K, 16K, 24K, 32K, Lightning16K, Mellum16K) at
rank 128 and rank 192, 14 rows per panel.

**This table ignores encoder cost, memory fit and trained quality.** It is a speed-versus-
compression screen on one frozen SIM shape and two small English panels. It is not a
selection. It cannot say that a candidate fits in RDRAM, that its head trains to the same
quality at the same rank, or that the on-console encoder is cheap.

- **Panel 1 (study-v2 dev split), assistant bytes/token.** native32K/r128 ranks first
  (6.152 B/s, +8.86% over native16K/r128), then native32K/r192, native24K/r128 and
  native24K/r192, then native16K, native12K. The baselines sit at the bottom: Lightning16K/r128
  ninth (5.057, between native12K and native8K), Mellum16K/r128 13th (4.967). Larger native
  vocab raises the proxy monotonically from 8K to 32K at r128.
- **Panel 2 (SCO-637 curriculum), reference text as the assistant analogue.** native32K/r128
  is still first (5.135), but only +0.43% over Mellum16K/r128 (5.113). That gap is inside the
  SCO-827 75-row bootstrap SD of 1.12 pp for the native16K-vs-Mellum delta, so call it a
  tie. Mellum16K/r128 (second) and Lightning16K/r128 (fourth) both beat native24K/r128
  (sixth, 5.022) by +1.82% and +0.50%, and native16K/r128 falls to ninth (4.901).
- **Panel-1 bias flag.** Panel 1 overstates the native tokenizers. Its phrases recur in the
  fit corpus all native tokenizers share. SCO-827 measured the effect for native16K only:
  +13.77% bytes/token over Mellum on panel 1 versus -4.66% on panel 2. The bias is not
  measured for the other native sizes, so the table does not correct for it. The flip of
  native16K against Mellum16K and Lightning16K between panel 1 and panel 2 is visible in
  tables 1 and 2 below. Trust the panel-2 ordering of native versus baseline rows more, and
  note that panel 2 is authored, eval-only and small (75 rows, 11,451 B).
- **Panel-2 coverage.** Panel-2 bytes/token exists for all 7 tokenizers (SCO-637 results),
  so nothing here is extrapolated from V16K. Panel 2 has no assistant or user labels: the
  `reference` text is used as the assistant analogue and `prompt` as the user analogue (same
  mapping as SECOND_PANEL_v1.md section 5). Pooled prompt-plus-reference is shown as well
  because it is the SCO-827 headline (+4.88% Mellum16K, +4.29% Lightning16K over native16K).
- **Rank 192 is pure cost in this table.** r192 shares its r128 twin's bytes/token, so its
  proxy is lower by -0.53% (8K), -0.76% (12K), -0.99% (16K), -1.42% (24K) and -1.84% (32K)
  on the SIM (ANALYTIC). Any case for r192 rests on trained quality, which the table cannot see.
- **Break-even.** Over native16K/r128 the extra Tick cost is +1.695% (V24K/r128) and +3.385%
  (V32K/r128), reproduced to three decimals from the SIM column. Both clear on both panels
  (bytes/token gain over native16K: +7.41% and +12.55% on panel 1; +4.21% and +8.33% on panel 2
  reference). Clearing break-even in this table does not mean the head fits: see section 3.

## 1. Method and inputs

| Input | Class | Role |
|---|---|---|
| `tick_30_arms.csv` (SHA-256 `f416e87113cbc710f536e8434c367e0c6a0d6ef8c9e93a84ccdf812d0589942e`) | SIM | `padded_tick_ms`, the v2 padded shape, in ms/token. `legacy_tick_ms` is a sensitivity check only and changes no ordering. |
| `tokenizer/aggregate_results.json` (SHA-256 `17d71acfe094f485da4ff6ac5c27f05c7c8e5304cc7918c09ee99fc0e5b85804`) | HOST | Panel-1 cross-check of the seven per-candidate results. |
| Seven panel-1 `*.result.json` under `training_panel/headrank_english_tokenizer_20261103_study_v2/` | HOST | Panel-1 tokens and bytes per candidate (each SHA pinned in the script and listed in the output JSON). |
| SCO-637 `second_panel_v1_run01/results.json` (SHA-256 `95ee81884ab5dc9f32633687dbb74e64137ab26c705419a852181f638ef0c3e0`) | HOST | Panel-2 tokens and bytes for all 7 tokenizers. This file is not in the SCO-633 input list; it is the only source of panel-2 numbers. |
| SCO-827 `run05/results.json` (SHA-256 `fe3158b8034e19cb8a2341a5889bd3ada9847c47782e3631f3730cf260712c52`) | HOST | Test cross-check only: independent reproduction of both panels to 6 decimals. |
| `DECISION.md` section 2 and section 5 | ANALYTIC | Anchor, break-evens and the panel-1 bytes/token table. Parsed in the test, not used to compute the rows. |

- The Tick CSV is read once, hashed, and parsed only if the digest matches. A mismatch
  stops the script before anything is parsed or written (exit code 2).
- SIM column: Tick values for V24K and V32K (vocabulary above 16,384) and for r192 are
  extrapolated axes of the 30-arm sweep, not measured points. The
  `sim_vocab_extrapolated__SIM` and `sim_rank_extrapolated__SIM` columns in the CSV mark
  this per row.
- The SIM shape is the old dense G5/R2/F1344 shape, not the MoE+Engram champion.
- Anchor: native16K/r128 = 827.127 ms/token (SIM). Break-even %
  = 100 × (ms(v, r) ÷ ms(16384, 128) − 1) (ANALYTIC).
- Panel 1 totals: 444 assistant messages, 153,850 B; 439 user messages, 101,662 B, identical
  for all candidates. Panel 2: 75 admitted rows, 11,451 B (prompt 4,333 B, reference 7,118 B).
- User-message bytes/token is reported separately (last table) and never enters the proxy.
  Tick is decode-step time, so no user bytes/s is computed.
- Every output row carries the label `SIM×HOST proxy`, the panel-1 bias flag, a caveat string
  and the source SHA-256 of the Tick CSV, the panel-1 result file, the aggregate and the
  panel-2 results.

## 2. Tables

The tables below are the exact output of `render_tables` in `english_bps_proxy_v1.py`; a
test fails if this section differs from the computed tables. Columns `proxy B/s` are
**SIM×HOST proxy**; `asst B/tok HOST` and `pooled B/tok HOST` are **HOST**;
`SIM ms/token` is **SIM**; the three percentage columns are **ANALYTIC**.

### Panel 1 (study-v2 dev split), assistant bytes/token, SIM×HOST proxy

| Rank | Candidate | r | SIM ms/token | asst B/tok HOST | proxy B/s | proxy vs native16K/r128 | B/tok vs native16K | Tick cost vs 16K/r128 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | native32K | 128 | 855.123 | 5.260548 | 6.152 | +8.86% | +12.55% | +3.385% |
| 2 | native32K | 192 | 871.189 | 5.260548 | 6.038 | +6.85% | +12.55% | +5.327% |
| 3 | native24K | 128 | 841.146 | 5.020559 | 5.969 | +5.62% | +7.41% | +1.695% |
| 4 | native24K | 192 | 853.264 | 5.020559 | 5.884 | +4.12% | +7.41% | +3.160% |
| 5 | native16K | 128 | 827.127 | 4.674161 | 5.651 | +0.00% | +0.00% | +0.000% |
| 6 | native16K | 192 | 835.381 | 4.674161 | 5.595 | -0.99% | +0.00% | +0.998% |
| 7 | native12K | 128 | 820.139 | 4.442167 | 5.416 | -4.15% | -4.96% | -0.845% |
| 8 | native12K | 192 | 826.377 | 4.442167 | 5.375 | -4.88% | -4.96% | -0.091% |
| 9 | Lightning16K | 128 | 827.127 | 4.183094 | 5.057 | -10.51% | -10.51% | +0.000% |
| 10 | native8K | 128 | 813.108 | 4.098950 | 5.041 | -10.79% | -12.31% | -1.695% |
| 11 | native8K | 192 | 817.415 | 4.098950 | 5.015 | -11.26% | -12.31% | -1.174% |
| 12 | Lightning16K | 192 | 835.381 | 4.183094 | 5.007 | -11.39% | -10.51% | +0.998% |
| 13 | Mellum16K | 128 | 827.127 | 4.108473 | 4.967 | -12.10% | -12.10% | +0.000% |
| 14 | Mellum16K | 192 | 835.381 | 4.108473 | 4.918 | -12.97% | -12.10% | +0.998% |

### Panel 2 (SCO-637 curriculum), reference = assistant analogue, SIM×HOST proxy

| Rank | Candidate | r | SIM ms/token | asst B/tok HOST | proxy B/s | proxy vs native16K/r128 | B/tok vs native16K | Tick cost vs 16K/r128 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | native32K | 128 | 855.123 | 4.391117 | 5.135 | +4.78% | +8.33% | +3.385% |
| 2 | Mellum16K | 128 | 827.127 | 4.229352 | 5.113 | +4.34% | +4.34% | +0.000% |
| 3 | Mellum16K | 192 | 835.381 | 4.229352 | 5.063 | +3.31% | +4.34% | +0.998% |
| 4 | Lightning16K | 128 | 827.127 | 4.174780 | 5.047 | +2.99% | +2.99% | +0.000% |
| 5 | native32K | 192 | 871.189 | 4.391117 | 5.040 | +2.85% | +8.33% | +5.327% |
| 6 | native24K | 128 | 841.146 | 4.224332 | 5.022 | +2.48% | +4.21% | +1.695% |
| 7 | Lightning16K | 192 | 835.381 | 4.174780 | 4.997 | +1.97% | +2.99% | +0.998% |
| 8 | native24K | 192 | 853.264 | 4.224332 | 4.951 | +1.02% | +4.21% | +3.160% |
| 9 | native16K | 128 | 827.127 | 4.053531 | 4.901 | +0.00% | +0.00% | +0.000% |
| 10 | native16K | 192 | 835.381 | 4.053531 | 4.852 | -0.99% | +0.00% | +0.998% |
| 11 | native12K | 128 | 820.139 | 3.902412 | 4.758 | -2.91% | -3.73% | -0.845% |
| 12 | native12K | 192 | 826.377 | 3.902412 | 4.722 | -3.64% | -3.73% | -0.091% |
| 13 | native8K | 128 | 813.108 | 3.618709 | 4.450 | -9.19% | -10.73% | -1.695% |
| 14 | native8K | 192 | 817.415 | 3.618709 | 4.427 | -9.67% | -10.73% | -1.174% |

### Panel 2 pooled (prompt + reference), SIM×HOST proxy

| Rank | Candidate | r | pooled B/tok HOST | proxy B/s | proxy vs native16K/r128 |
|---|---|---:|---:|---:|---:|
| 1 | native32K | 128 | 4.205288 | 4.918 | +5.29% |
| 2 | Mellum16K | 128 | 4.052017 | 4.899 | +4.88% |
| 3 | Lightning16K | 128 | 4.029205 | 4.871 | +4.29% |
| 4 | Mellum16K | 192 | 4.052017 | 4.851 | +3.85% |
| 5 | native32K | 192 | 4.205288 | 4.827 | +3.35% |
| 6 | Lightning16K | 192 | 4.029205 | 4.823 | +3.26% |
| 7 | native24K | 128 | 4.029205 | 4.790 | +2.55% |
| 8 | native24K | 192 | 4.029205 | 4.722 | +1.10% |
| 9 | native16K | 128 | 3.863360 | 4.671 | +0.00% |
| 10 | native16K | 192 | 3.863360 | 4.625 | -0.99% |
| 11 | native12K | 128 | 3.696256 | 4.507 | -3.51% |
| 12 | native12K | 192 | 3.696256 | 4.473 | -4.24% |
| 13 | native8K | 128 | 3.451175 | 4.244 | -9.13% |
| 14 | native8K | 192 | 3.451175 | 4.222 | -9.61% |

### User-message bytes/token, reported separately (HOST; input side, not in the proxy)

| Candidate | P1 user B/tok | P1 rank | P2 prompt B/tok | P2 rank |
|---|---|---:|---:|---:|
| native8K | 3.896141 | 7 | 3.207254 | 7 |
| native12K | 4.246710 | 5 | 3.401099 | 6 |
| native16K | 4.448713 | 3 | 3.586921 | 5 |
| native24K | 4.755894 | 2 | 3.745030 | 4 |
| native32K | 4.965420 | 1 | 3.931942 | 1 |
| Lightning16K | 4.268464 | 4 | 3.810906 | 2 |
| Mellum16K | 4.228165 | 6 | 3.790901 | 3 |


## 3. Reading the tables

1. **Break-even clearing.** `Tick cost vs 16K/r128` is the break-even bytes/token gain a row
   must show to match native16K/r128 on proxy B/s; `B/tok vs native16K` is the gain it has.
   A row beats native16K/r128 exactly when the second exceeds the first. native24K/r128
   (+4.21% against +1.695% on panel 2) and native32K/r128 (+8.33% against +3.385%) clear it.
   native16K/r192 does not beat native16K/r128 by construction: same bytes/token, +0.998% cost.
2. **Panel-1 bias.** Panel 1 puts native16K 4.674 B/tok above Mellum16K 4.108 and Lightning16K
   4.183; panel 2 reference puts it at 4.054, below Mellum16K 4.229 and Lightning16K 4.175.
   The panel-1 native advantage over the baselines should be discounted. The ordering among
   the native sizes (8K < 12K < 16K < 24K < 32K) holds on both panels. How much of the panel-1 gap to the
   baselines is bias at 24K and 32K is not measured. On panel 2 native24K/r128 (5.022) is
   below Mellum16K/r128 (5.113) and Lightning16K/r128 (5.047), so the panel-1 native
   advantage over the baselines at 24K does not appear on panel 2, while native32K/r128
   (5.135) is level with Mellum16K/r128 within noise.
3. **Noise.** SCO-827 gives a 75-row bootstrap SD of 1.12 pp for the native16K-vs-Mellum
   delta on panel 2. Differences smaller than about 1 pp on panel 2 (native32K/r128 vs
   Mellum16K/r128, Lightning16K/r128 vs native24K/r128) are not a ranking.
4. **Memory.** DECISION.md section 2 (ANALYTIC, cited, not recomputed) lists the revised
   old-dense stretch margins: 16K/r128 +1,188,732 B, 16K/r192 +643,324 B, 24K/r128
   +562,044 B, 32K/r128 -64,644 B. The top proxy row on both panels, native32K/r128, is the
   one with a negative margin. The proxy does not include this; that is the point of
   "ignores memory fit". The Tick CSV's own legacy margin column is the superseded optimistic
   screen from before that revision and is deliberately not carried into this table.
5. **Pooled panel-2 ties.** native24K and Lightning16K show the same pooled bytes/token
   (4.029205) because both tokenize the 75 rows into the same total of 2,842 tokens
   (1,157 + 1,685 versus 1,137 + 1,705 for prompt and reference). It is an integer coincidence.
6. **Control tokens.** Special and EOS tokens are ignored in the byte counts; bytes/token is
   over text tokens only.
7. **User side.** User-message bytes/token is input-side. native32K is first on both panels
   and native24K second on panel 1, but on panel 2 the baselines Lightning16K and Mellum16K
   move above native24K, mirroring the assistant-side flip.

## 4. Limits

- **Encoder cost, memory fit and trained quality are not in the table.** A larger vocabulary
  also grows the embedding and head storage, the on-cart tokenizer tables and the encode
  time, and the quality a head reaches after training at rank 128 versus 192 is unknown here.
- SIM is one frozen Tick shape (old dense G5/R2/F1344, fast-PI, `p5_sd8_hold_steady`). V24K,
  V32K (vocabulary above 16,384) and r192 are extrapolated Tick axes.
- Two small English panels. Panel 1 is biased toward native tokenizers (flagged on every
  native row in the CSV `panel1_bias_flag` column). Panel 2 is authored, eval-only and
  small (75 rows).
- bytes/token is a compression ratio, not accepted-text throughput: it assumes every decode
  step emits one token of the average size, and ignores sampling, rejection, stop handling
  and the prefill of user text.
- The native16K cap48 variant is not included (not requested).

## 5. Reproduction and files

```
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
uv run --offline --no-project --with numpy --with pytest python -B -m pytest -q -p no:cacheprovider \
  missions/headrank-english-tokenizer-20261103/study-v2/followups/test_english_bps_proxy_v1.py
uv run --offline --no-project --with numpy python -B \
  missions/headrank-english-tokenizer-20261103/study-v2/followups/english_bps_proxy_v1.py \
  --out /Volumes/NVM/Tensor64-Private/working/overnight-sco627/SCO-633 [--include PYTEST_LOG]
```

The script is stdlib-only (numpy is passed to uv but unused). The output directory must not
exist; it is created write-once.

Repo files (this directory): `english_bps_proxy_v1.py`, `test_english_bps_proxy_v1.py`,
`ENGLISH_BPS_PROXY_v1.md`.

Private files in `/Volumes/NVM/Tensor64-Private/working/overnight-sco627/SCO-633/`:
`english_bps_proxy_v1.csv` (14 rows per panel with all columns and source SHAs),
`english_bps_proxy_v1.json` (rows, rankings, inputs, limits), `english_bps_proxy_v1_tables.md`
(the tables above), `pytest.log` and `SHA256_MANIFEST.json`.
