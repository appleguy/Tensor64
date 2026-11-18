# b-2lec console runbook: production-route codec paired-GEMV probe (rerun-only)

Source: `benchmarks/n64/g3_codec_command_probe` (route-aware packer, this commit). Host/Ares only so far; NO console data yet.

## ROMs (private, built from this commit; do not rebuild on console day)
Dir `/Volumes/NVM/Tensor64-Private/working/b2lec-prod-route/`
| fmt | ROM | ROM sha256[:16] | ring output CRC (20 rec x 2 visits) | last-record CRC |
| 0 Q4 | format0/probe0.z64 | a5d34d08e4f22a6b | 40f41c10 | b077deac |
| 1 lossless | format1/probe1.z64 | 0b2ad85d852fa874 | 40f41c10 (== Q4) | 7f244530 |
| 2 Q3 | format2/probe2.z64 | a61aa4abf9426aae | 814c1c42 (own integer oracle) | 62fe3db7 |
Ares logs (ares{0,1,2}.log, same dir) pass `verify_logs.py`: legacy Run, mixed raw/compressed, 3x144 samples, 3x99,840 output visits, PI CRCs; no cached-destination warnings.

## What changed vs 8a36fc81 / c83e1bc2
Per layer the ring now carries shared + the **worst lossless-encoded routed expert of 10** (Tick's pricing basis), not expert 0. Routes by layer: `0,9,8,2,9,0,8,7,1,7` (layer 0 stays expert 0 for the trained_expected fixtures). Route is format-independent, so Q4/lossless CRCs stay comparable. Slot sizes: max Q4/lossless/Q3 883,648/757,504/666,560 B.

## Console procedure (one session; SC64 owner must release first)
1. Load each ROM, run to `T64IRQ,DONE,ok=1` / `CODEC_OBSERVED_DONE=1`. Pass = log CRCs above bit-equal (physical = correct cache/DMA ordering, which Ares cannot prove).
2. ABBA order: Q4, LL, Q3, Q3, LL, Q4 (power-cycle between ROMs); repeat the block 2x. Discard a block if any CRC differs.
3. Timed samples inside each ROM: 144 per ROM, 32-row stripes at 1/2/8/11 groups on PI-fetched trained records (ABBA inside the ROM already).

## What each number separates
- body = per-group slope across 1/2/8/11 groups in Q4 ROM (compare 590.8 polled / 434.2 IRQ calibrations).
- command/setup = intercept of the same fit (CPU marshalling is outside the window; queue + DMA setup + Count poll inside).
- decode = (LL slope - Q4 slope) and (Q3 slope - Q4 slope) per group; Tick assumes +64 / +0..32 ticks/group. Payload DMA + decode are serialized here, so this is an upper bound on decode exposure, not the overlapped pipeline.
- PI interference = ring `pi_start/pi_end/consumer_*` Count intervals (`analyze_ring.py`); not exclusive RSP service.

## 608 vs 435 scope (on paper, existing data)
- 607.451: legacy UNPAIRED `ScaledGemv_Batch` four-tile body, resident inputs, CPU Count, empty-control subtraction + slope; no PI, no command DMA (README, TICK_BOUND_SCOPE.md).
- 590.8 idle / 596.9 with alternating CPU-polled PI: paired-command probe (+6.0, ~1.0% PI cost).
- 434.2 (IRQ chain) / 434.2 (polled 64 KiB): standalone paired probe slope, rounds to 435.
So 608 is a different body (unpaired, per-matrix-group), not a PI/IRQ artifact; the 597->435 gap between two paired probes is NOT explained by existing data (candidates: group counted per paired vs per single matrix, i.e. ~x0.73; fixture geometry). Not resolvable without console: this ROM's Q4 slope with groups counted per K-group, on the same paired body, is the arbiter. Do not apply either as a global offset until then.

## Remaining gaps (not console-blocking, but limit claims)
Synthetic activations (not chained layer data); compressed payload DMA/decode not overlapped with GEMV; 20-record shared+one-expert route is a single token's worth, fixed route; IMEM 3808/4072/3984, DMEM 3984 of 4096 fit with the legacy Run overlay (prod ELF 3840/4096 IMEM) but only 24 B IMEM headroom for lossless.

## CONSOLE RESULTS (pass 2; 12 SC64 sessions ABBA 0,1,2,2,1,0 x2, one sc64_session per ROM, logs `/Volumes/NVM/Tensor64-Private/working/b2lec-console/abba/run{0..11}/console_f{fmt}.log`; runner `scripts/run_b2lec_codec_probe_physical.py`, analysis `benchmarks/n64/g3_codec_command_probe/analyze_console.py`)
- Correctness: all 12 logs `DONE ok=1`; ring output CRC pairs (20 rec x 2 visits) bit-equal to Ares for Q4, lossless, Q3 (Q4==LL, Q3 own oracle). No block discarded.
- Repeatability: slopes agree within 0.2% across the 4 runs per format.
- Slopes, ticks per 32-row command and K-group (at 16 repeated commands; slope vs groups 1/2/8, 11 for fixture 2), mode 0:
  | fmt | slope/tile-group | intercept/16-command window | note |
  | Q4 | 524 (fx0/1), 564 (fx2, 11-group matrix) | 7.5-9.8k | body |
  | LL | 51,205-52,260 | ~0 | +51.2k decode over Q4 |
  | Q3 | 41,337-41,375 | ~7k | +40.8k decode over Q4 |
- Scaling with repeated commands (2/4/8/16) is linear: Q4 ~528/tile-group + ~1.9k fixed; LL/Q3 decode scales per tile-group, i.e. the probe's serial RSP decode is paid every tile-group, NOT once per group and not overlapped.
- Q4 intercept ~7.5–9.8k ticks per 16-command batch (queue + DMA setup + Count poll; see scope correction below); LL/Q3 intercept is absorbed by decode noise (cannot be separated).
- Decode: LL +51.2k, Q3 +40.8k ticks per tile-group = ~98x / ~78x the Q4 body. Tick's assumed +64 (LL) / +0..32 (Q3) per group is off by ~800x for THIS decoder (serial, RSP, not overlapped). Decoder as built cannot meet the 2 tok/s plan; needs a ~100x cheaper decode or only the raw-fallback/bit-pack path.
- 608 vs 435 resolved: same paired body in a production-route ROM measures 524 (Q4 mode 0 and mode 1/PI-active agree within 1%, PI cost ~0 at this scope). 608 = unpaired body; 597 (polled) and 435 (IRQ standalone) are both different from 524 -> 435 is NOT reproduced by the production-route paired Q4 body; use 524 for paired body repricing until the 435 fixture is shown to count a different unit. Applied as `fast_paired_measured524` and `fast_*_measured_decode` scenarios in `analyze_path_2toks.py`; NOT applied as the global default.
- Tick repricing (`python -m codesign.tick_e2e.analyze_path_2toks`, repo .venv; cadence ms/token): baseline 803.2; paired_body(435) 788.4; fast_paired(435) 670.4; **fast_paired_measured524 678.0** (+7.6 ms vs 435, body repriced); fast_q3_paired_decode64 631.1 (old assumption); **fast_q3_measured_decode 23,168; fast_ll_measured_decode 28,919** (serial non-overlapped decode upper bound; probe re-decodes per tile-group, so the real pipeline could be far less, but the decoder is ~100x the Tick budget per decoded unit). Decode, not body or PI, is the blocker.

## Command-window scope correction (2026-11-18)

The probe passes `commands` to the field named `tiles`: the timed loop
enqueues **2/4/8/16 repeated 32-row RSP commands**, each with 1/2/8 (or 11)
64-column groups. A 32-row command corresponds to four 8-row physical
tiles. The previous 7.5–9.8k "per stripe" is a zero-groups intercept for
an entire **16-command** batch, not a per-command cost. Dividing by 16 and then adding the result to
each K-group, as the old sweep did, repeats the per-command cost once
per group instead of once per command. CPU enqueue,
sync/flush, and DMA all sit inside the Count window. The slope is per
(command, K-group), not an exclusive compute timer.

Replayed all 12 physical ABBA logs (1,728 samples), with exact format,
terminal, Count-delta and geometry checks, all sample output CRCs, and
20 × 2 ring CRCs per log
against retained Ares. Q4/lossless Ares ring outputs also match. The
[receipt](b2lec_command_scope_receipt.json) hashes all inputs. Fit each
fixture/mode/run on cell medians as
`window_ticks + commands × setup_ticks + commands × groups × group_ticks`.
For Q4, medians across four PI-idle runs:

| Fixture | Window ticks | Marginal command ticks | (Command, K-group) ticks | Aggregate 16-command intercept |
|---|---:|---:|---:|---:|
| 0 | 1,145 | 400 | 524 | 7,554 |
| 1 | 593 | 562 | 524 | 9,580 |
| 2 | 614 | 494 | 569 | 8,521 |

These are regression coefficients, not isolated hardware costs. Holding out
all 16-command cells and fitting 2/4/8 gives up to **11.87%** absolute Q4
error PI-idle and **39.32%** with the PI-active mode (especially small
group count). Lossless/Q3 remain orders of magnitude above the Q4 body
in this serial probe. Negative fitted lossless intercepts are evidence
against reading the coefficients as disjoint stage durations.

**Tick action:** remove the invalid additive aggregate-setup scenarios
from the decode sweep. Retain 524 as the explicit *probe-scope*
sensitivity, not an in-situ calibration. For example, the `p00.q` replay
already separately prices 128 × 1,024 B weight DMA, 16 scale DMAs and one
activation DMA; `rsp_submit`, sums DMA and output DMA price zero only in
the priced-only projection. Neither zero nor double-charging those
events with the full probe-window intercept is defensible. The next
separately admitted stamp must bind actual whole-matrix command enqueue,
first SP DMA, first/last group, output DMA and retirement; use different
group geometry as held-out. The existing
[KeyDot/ValueDot stamp design](RSP_SP_DMA_NEXT_STAMP.md) supplies the
inclusive/exclusive evidence contract, not a scaled-GEMV calibration.
Until then do not promote a new command
price or nominate serial entropy.

```sh
python3 -m codesign.tick_e2e.b2lec_command_scope /Volumes/NVM/Tensor64-Private/working \
  | diff -u codesign/tick_e2e/b2lec_command_scope_receipt.json -
```
