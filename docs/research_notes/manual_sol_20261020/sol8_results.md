# SOL8 CPU-side decoder results
Updated 2026-10-20; **first unit = HOST planning, NO SOL8 physical run**.
No SOL8 speedup, regression, or console bit-exactness is claimed yet.

## Baseline evidence, not SOL8

**MEASURED-PHYS** from existing strict N64 VI-off sessions, model
127 prefill + 1 timed token per prompt x five prompts:

| Reference capture | Status | ms/token |
|---|---|---:|
| `/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/run_r1_mode_1/strict.json` | `accepted_bit_exact` | 438.5220565 |
| `/Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/run_r2_mode_1/strict.json` | `accepted_bit_exact` | 438.5139755 |

ROM SHA256 `db173eeed2b236aa972f57b6407501feaec23b5d5399d957272521caf51a6df8`.
Immutable baseline oracle SHA256 `d3d52fa409aa4a5458c5e840035591005a85433ccb85a5383d5d44432ce12407`.

**MEASURED-PHYS** prompt 0 decode stage slices from first strict capture
(not an across-prompt mean; CPU+RSP phases may overlap after SOL8 scheduling):

| Stage | Baseline ms/token |
|---|---:|
| body GEMV | 211.831 |
| head RSP | 34.398 |
| asoft CPU | 49.771 |
| act CPU | 42.709 |
| norm CPU | 21.838 |
| quant CPU | 19.138 |
| epilogue CPU | 16.693 |
| akey CPU | 13.175 |
| aval CPU | 10.607 |
| aquant CPU | 8.037 |
| rope CPU | 4.609 |
| embed CPU | 2.205 |
| afin CPU | 2.048 |
| kvstore CPU | 0.901 |

**ANALYTIC normalization of those MEASURED-PHYS baseline stage costs**
(source-verified element counts for one timed decode, 93.75 MHz CPU clock):

| Stage | Denominator used | CPU cycles/element | Interpretation |
|---|---:|---:|---|
| asoft | 12 steps x 8 heads x 128 positions = 12,288 | 379.73 | complete head-position work incl. exp/quant/flush amortization |
| act | 12 x (1024 SwiGLU + 2 x 512 residual) = 24,576 | 162.92 | mixed stage, **not** isolated SwiGLU latency |
| norm | (12 x 2 + 1) x 512 = 12,800 | 159.95 | fused RMSNorm and activation quantization |
| quant | 12 x (512 attention output + 1024 FFN activation) = 18,432 | 97.34 | standalone activation quantization |
| epilogue | 51,968 result elements incl. tied head | 30.11 | mixed body/head, GEMV output materialization |

These cycle/element quantities are **ANALYTIC ratios**, not independent
cycle-counter experiments. Re-measure after any changed stage; do not treat
a overlapped stage timing as directly additive to elapsed time.

## HOST-only first-turn checks

- Read `AGENTS.md`, SC64 sharing and workflow rules, provenance skills,
  z-agent HIL skill, standalone N64 corpus navigation and cache-coherency
  skill; selected Lane H.
- `./scripts/check_upstream_main_only.sh`: PASS (only main).
- Original oracle = VI-off control expected JSON byte-for-byte: **HOST PASS**.
- `python3 -m unittest discover -s benchmarks/n64/sol8_cpu -p 'test_*.py' -v`:
  **5/5 HOST PASS**, including deliberate ID, CRC, contract and prompt-count
  rejection cases.
- `python3 benchmarks/n64/sol8_cpu/check_oracle.py --reference
  /Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/full_decoder_sol5/expected.json
  --candidate /Volumes/NVM/Tensor64-Private/working/vi_mode_ab_v2/vi_mode_1`:
  **HOST PASS**, all five prompts, candidate manifest SHA binding checked.
- No candidate ROM built, no prediction frozen yet, no reservation or SC64
  session taken, no physical capture. Existing other-agent dirty files left
  untouched.

## Candidate series ledger

| Increment | Candidate build/ROM SHA | Forecast commit | Independent HOST oracle | Physical strict sessions | Raw A/B delta | Layout-controlled delta |
|---|---|---|---|---|---|---|
| 1 W7 P6 port | NOT BUILT | NOT FROZEN | NOT RUN | 0 | N/A | N/A |
| 2 CPU stage optimization | NOT BUILT | NOT FROZEN | NOT RUN | 0 | N/A | N/A |

**Next unit**: isolated candidate builder adapter + W7 P6 host numerical
equivalence. Do not take the SC64 until an independent oracle passes and
whole-token/per-stage prediction with 80% interval is committed.
