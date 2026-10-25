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
- Parameters are the init prior; trained heads can concentrate near slow decay or have larger dt-by-x dynamics. Falsifier (run, see the section below): run the same emulation on a trained Mamba2 checkpoint (for example the public pure Mamba2-130M named in the arm draft, CPU only) or on the first CE-only hybrid checkpoint; if its slow-head state needs more than two bits of headroom or the int16 error exceeds 1%, this note's conclusion weakens. Fetching a checkpoint was not done here.
- Error is measured on the scan output only, not on BPB; the arm draft's per-arm INT4/QAT gate and downstream tolerance are unchanged. Input activations (x, B, C, dt) are assumed already quantised to Q15 at the measured error, not to INT8.
- Oracle-calibrated scales are a best case; a calibration-free scale policy was not tested.
- Exploratory (no preregistration); nothing here changes a gate. Proposal for the arm draft's freeze: state format int16 with per-head scale and at least one bit of headroom; INT8 state excluded from the arm; add a saturation counter to the host oracle for the first hybrid checkpoint.

## Falsifier run on a trained checkpoint (11:1x PM PDT, same day; HOST)
`trained_checkpoint_oracle.py` captures the real scan inputs of the public Mamba2-130M (HF conversion AntonV/mamba2-130m-hf, safetensors, 24 layers, 24 heads x 64, N 128; fetched to a tmp dir, not committed) on four 256-token windows of this repo's own docs (4 x 24 x 24 = 2,304 head-windows) and runs the same float64 reference and overlay arithmetic with the same oracle per-head scales. Result file `trained_checkpoint_result_v1.json`. The note's falsifier ("more than two bits of headroom, or int16 error above 1%") is **partly triggered**:
| quantity (2,304 head-windows) | init prior (192 heads) | trained Mamba2-130M |
|---|---|---|
| heads with decay gap < 0.01 | about 9% | **20.1%** (9.7% below 0.003) |
| int16, tight range: median / p90 / p99 / max rel-RMS error of y | 3e-4 / n.a. / n.a. / n.a. | 0.19% / 0.66% / 2.0% / 9.7% |
| head-windows above 1% / above 5% error (int16 tight) | none seen | 5.2% / 0.2% (16% of the slow heads exceed 1%, 2.5% of the others) |
| worst layer median error | n.a. | 1.2% (layer 19; all other layers below 0.5%) |
| 1 bit / 2 bits of extra headroom, median | 2x / 3-4x the tight error | 0.26% / 0.44% (more headroom now costs, it does not help: above-1% share 9.8% / 20.2%) |
| INT8 state, median error of y | 5-11% | **42%** (max 192%) |
| Q15 quantisation of r, c, B, C alone (float state) | 1e-4 to 4e-4 | 2e-4 median, 2.1e-3 max |
| peak/rms of B, C per layer window | about 4.5 (Gaussian) | B median 14.8 (max 38), C median 12.6 (max 31) |
Reading: int16 state still tracks the trained scan (median 0.19%) and INT8 state is out, but the init-prior number was about 10x optimistic. The coefficient error is small (0.02%), so the excess is state rounding, and the trained B and C have heavy outliers (peak/rms about 15 against 4.5): the state scale follows the outlier-driven maximum, so typical entries use about log2(15) = 3.9 fewer bits (HYPOTHESIS, not confirmed: clipping B and C at 8 or 5 sigma instead makes it far worse, median 2.6% / 8.0%, 86% / 100% of head-windows above 1%, so the outliers carry signal and clipping does not isolate resolution; a wider-state or per-channel-scale emulation would). Practical consequences for the arm draft's freeze: (1) the int16 gate for a trained hybrid should be stated per layer and per decay class on a trained checkpoint, with the 1% line from this note, not the prior's 0.2%; (2) per-channel B scaling (which the overlay's per-row r and c cannot express) or a wider state are the levers to test, not clipping; (3) slow heads (gap < 0.01, 20% of heads here) are where the error concentrates, so the ctx-1,024 stage matters more than ctx 256; (4) this is Mamba2-130M on English-and-markdown docs, a 130M-parameter model trained on 300B tokens, not a Tensor64-sized CE-only hybrid, so it bounds the question and does not predict our arm. The scan row's N 128 here against N 64 in the trunk example does not change the per-row arithmetic. Not done: any N64 cost, a BPB effect, a calibration-free scale policy.

## Reproduce
`cd experiments/mamba2_scan_precision_v1 && python3 scan_precision.py --out out.json` (about 80 s CPU), `python3 -m pytest -q` (2 tests). Committed result `scan_precision_result_v1.json` holds the script SHA-256.
