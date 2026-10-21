# SOL11 scoring rule v1 (t64-codesign, 2026-10-21 11:3x PDT; committed before any SOL11 console session)

Scores `sol11_frozen_predictions_v1.json` (sha256 in `sol11_frozen_predictions_v1.sha256`, unchanged). Data: X5 v6 build
`build_sol11_r1` (standin = control, real = `X5V6_ENGRAM_REAL=1`, same commit), shape g3l2 (C4), case `p5_sd8_hold_steady`.
Sessions interleaved standin/real x3 (`tmp/t64-codesign/sol11_batch.sh`). Only strict-PASS sessions count (real: host replay
reproduces every timed token); n printed per item; 0 sessions = PENDING. 46,875,000 ticks/s. HIT iff lo <= median <= hi.

Per session, per-token values are the mean of timed tokens j=1 and j=2 (the v6 `steady_ms` convention):
- (a) `a_engram_TOKEN_delta_vs_standin_ms` = median_real(engram_ticks) - median_standin(engram_ticks), ms (`X5_ENGRAM_TOK`).
- (a') `a_engram_total_compute_ms` = median_real(engram_ticks) ms (decode + quant + fused GEMV + epilogue; no SD read service).
- (b) `b_fused_GEMV_wholecall_MMAC_per_s` = 524,288 / (median_real(gemv_ticks) / 46.875e6) / 1e6.
- (c) `c_g3l2_p5_sd8_hold_steady_wall_delta_ms` = median_real(wall) - median_standin(wall), wall = (period1_ms + period2_ms) / 2
  (`cases.p5_sd8_hold_steady.steady`); (c') `c_total_wall_ms` = median_real(wall). Also reported: delta vs the frozen 579.1 baseline.
- (d) `d_DMEM_overlay_owned_bytes` = bytes owned by the `rsp_scaled_i4` overlay in the built ucode (state + constants).
- (e) probability item: outcome 1 iff all 3 real sessions are bit-exact (all 1024 Q6 via `cpu_ref_match`, and host replay equal on
  x_before/K/V/x_after CRCs and logits CRCs for every timed token); Brier = (0.90 - outcome)^2.
Residual % = (median - point) / point * 100. Also reported, not scored: spread, per-stage medians (decode/quant/gemv/epilogue).
Fresh3 `t64_17` answers (GLM-5.3 Flash, DeepSeek V4.1 Flash) are scored on the same measured values: (a) = (a'), (b) = (b),
(c) = (c) delta, (d) = (d); hit/miss + absolute error.
