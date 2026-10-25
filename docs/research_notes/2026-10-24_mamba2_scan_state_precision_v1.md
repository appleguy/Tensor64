# Mamba2 scan state precision on the existing int16 RSP arithmetic (t64-codesign, 2026-10-24 PDT; HOST numerical, exploratory)

Owner redirect (via zagent-lead, 10-24 evening): shift to distillation and model architecture. Owner question 8:3x PM: "Does the new fast PI enable different model arch? Should Mamba2 be on the list?" This note fills one item that the Mamba2 hybrid arm draft (`2026-10-24_arm_prereg_draft_mamba2_hybrid_v1.md`, Amendment 1 item 4 and the quantisation bullet) left as HYPOTHESIS: does a fixed-point scan state hold up? Labels: HOST = computed here, ANALYTIC = arithmetic, UNKNOWN = no number exists. No console, GPU or checkpoint was used; the result is not a physical or Tick number.

## Method
`experiments/mamba2_scan_precision_v1/scan_precision.py` emulates exactly the update of `rsp_mamba_scan.S`: `st' = sat16((st*r_q15 + B_q15*c_q15 + 0x4000) >> 15)` (vmulf + vmacf, round half up, floor shift, saturating), `y = sum_n C_q15[n]*st[n]` exact. Reference is a float64 scan on the same draw. Inputs follow the Mamba2 initialisation prior (A ~ -U(1,16), dt ~ logU(1e-3,1e-1) per head with lognormal per-token jitter sigma 0.3, x/B/C ~ N(0,1)); 24 seeds; two geometries (this project's frozen trunk: 8 heads x 64 x N 64, and the Falcon overlay's 768 rows). Metric: relative RMS error of the scan output y per head, bucketed by the head's mean decay gap 1-r (slow heads have gap near 0). Scales are per head and oracle-calibrated on the float pass (best case): full scale = float max|state| / mult, and the injection scale is floored at max|c| so the coefficient itself never clips (the overlay has no shift between B*c and the state, so state scale = SB*Sc is forced). `coef-only` repeats the float scan with the Q15-quantised r, c, B, C to separate coefficient from state error. Nothing is fitted; the draw seeds (1000+s) are the only free choice.

## Result (frozen trunk geometry, 192 heads; median / max relative RMS error of y)
| state format and range | gap<0.003 (n=3) | 0.003-0.01 (14) | 0.01-0.03 (37) | 0.03-0.1 (61) | 0.1-0.3 (43) | >0.3 (34) |
|---|---|---|---|---|---|---|
| int16, tight range (mult 1), ctx 256 | 5e-4 | 4e-4 | 3e-4 | 2e-4 | 2e-4 | 2e-4 |
| int16, 1 bit headroom (mult 0.5), ctx 256 | 9e-4 | 8e-4 | 5e-4 | 4e-4 | 3e-4 | 3e-4 |
| int16, 2 bits headroom (mult 0.25), ctx 256 | 1.8e-3 | 1.5e-3 | 1.0e-3 | 7e-4 | 7e-4 | 6e-4 |
| int16, 1 bit headroom, ctx 1,024 | 1.3e-3 | 9e-4 | 6e-4 | 4e-4 | 4e-4 | 4e-4 |
| int16, range too small (mult 2, state saturates), ctx 256 | **9.1%** | **5.5%** | 0.56% | 2e-4 | 2e-4 | 2e-4 |
| int16, range too small, ctx 1,024 | **10.5%** | **3.5%** | 4e-4 | 3e-4 | 3e-4 | 3e-4 |
| 12-bit state (multiples of 16 LSB), tight, ctx 256 | 1.2% | 0.95% | 0.56% | 0.42% | 0.37% | 0.36% |
| 8-bit state (multiples of 256 LSB), tight, ctx 256 | **10.9%** | **9.7%** | 6.4% | 5.7% | 5.7% | 5.6% |
In the non-saturating int16 rows the maximum over heads in a bucket is at most about 2x the median; the saturating rows reach 14% and 8-bit state 13% (JSON `full_max`). Falcon-overlay geometry (24 heads x 32 rows, 24 seeds) gives the same pattern (`scan_precision_result_v1.json`). Coefficient quantisation alone (Q15 r, c, B, C, float state) costs 1e-4 to 4e-4 in every row, so the int16 error is mostly state rounding, and it is small.

## Reading (HOST, on the init prior only)
1. **int16 state is not the blocker.** With a calibrated per-head range, the scan output differs from float64 by under 0.2% (rms) in every decay class at ctx 256 and 1,024; slow heads cost about 2x the fast ones. The exact-formula update is therefore a usable numerical contract for the hybrid arm's scan, and the "float vs fixed-point at INT16/INT8 state" oracle the arm draft asked for (Amendment 1 item 4) exists now for INT16 and shows INT8 state is the wrong format: 5-11% error on y before any other quantisation, 12-bit is borderline (0.4-1.2%).
2. **The failure mode is range, not rounding.** If the state full scale is half the float maximum, the slow heads (gap < 0.03, about 28% of heads (54 of 192) under the prior) saturate and lose 0.6-10% of y, while fast heads are untouched. One bit of headroom costs only 2x the (tiny) error; two bits 3-4x. The deployment consequence is a per-head scale from a calibration pass plus at least one bit of headroom, and a saturation counter, not a single global scale. A trained checkpoint's slow-head state maxima are UNKNOWN here and decide the real headroom.
3. **Cost is still UNKNOWN.** This is accuracy only. Memory for the trunk geometry is 8 x 64 x 64 x 2 B = 64 KiB of int16 state per scan layer (ANALYTIC), 320 KiB for five layers, and the per-token RSP scan time has no physical stopwatch and no Tick stage (that is the open Tick scan-stage item, ChatGPT queue C row 12 and the Mamba2 scan-cost row 11); the 3.1 s/token Falcon figure is Ares guest time, not a console number.

## Limits and falsifiers
- Parameters are the init prior; trained heads can concentrate near slow decay or have larger dt-by-x dynamics. Falsifier: run the same emulation on a trained Mamba2 checkpoint (for example the public pure Mamba2-130M named in the arm draft, CPU only) or on the first CE-only hybrid checkpoint; if its slow-head state needs more than two bits of headroom or the int16 error exceeds 1%, this note's conclusion weakens. Fetching a checkpoint was not done here.
- Error is measured on the scan output only, not on BPB; the arm draft's per-arm INT4/QAT gate and downstream tolerance are unchanged. Input activations (x, B, C, dt) are assumed already quantised to Q15 at the measured error, not to INT8.
- Oracle-calibrated scales are a best case; a calibration-free scale policy was not tested.
- Exploratory (no preregistration); nothing here changes a gate. Proposal for the arm draft's freeze: state format int16 with per-head scale and at least one bit of headroom; INT8 state excluded from the arm; add a saturation counter to the host oracle for the first hybrid checkpoint.

## Reproduce
`cd experiments/mamba2_scan_precision_v1 && python3 scan_precision.py --out out.json` (about 80 s CPU), `python3 -m pytest -q` (2 tests). Committed result `scan_precision_result_v1.json` holds the script SHA-256.
