# Pebble-25M per-token schedule on N64: CP-SAT (2026-12-01)

Status: **complete for the schedule study**. All variants below ran serially on
mac.local under `nice -n 10`, one solver at a time, 11 workers, 180 s each.
Every number is SIM-CPSAT over MEASURED-PHYS + ANALYTIC + SIM-PIPE inputs; none
is a console measurement.

Script: `scripts/pebble_cpsat_token_schedule.py` (OR-Tools 10.0.0 CP-SAT,
commit 4940299a4). It ran in `~/T64-build/cpsat-pebble-20261201`.

## Headline

| Case | s/token | tok/s | CP-SAT lower bound | gap | run |
|---|---|---|---|---|---|
| As-is: no pipelining, CPU fp16 scan, 256 KiB stage, strict 7,597,480 B budget | **1.3827** | 0.723 | 1.3827 | 0 % (OPTIMAL) | quick2 |
| B contract-opt: pipelining, free buffer, free pins, per-layer CPU fp16/fp32 scan | **0.8893** | 1.125 | 0.8609 | 3.19 % | serial2 |
| B cross-check (same config) | 0.8904 | 1.123 | 0.8777 | 1.43 % | quick2 |
| C full-opt: B plus RSP INT16 scan and RSP attention allowed | 0.9000 | 1.111 | 0.8557 | 4.92 % | serial2 |
| C cross-check (same config) | 0.8944 | 1.118 | 0.8792 | 1.70 % | quick2 |
| Ledger PI floor (`ULTRA_DECISION_LEDGER`) | 0.7613 | 1.314 | n/a | n/a | analytic, reproduced |

The best evidenced schedule is **0.889 s/token (1.125 tok/s)**. Its proven lower
bound is 0.861 s at central costs and the strict budget. C is a superset of B,
so its true optimum is at most B's; its incumbent is slightly worse only because
the 180 s search did not finish (gap 4.9 % versus 3.2 %). The two B runs agree to
1.1 ms/token, so the headline is stable across runs.

## Optimal schedule (B, 0.8893 s)

- Pinned matrices: `blocks.3.wo.weight` (206,720 B) and
  `blocks.7.wqkv.weight` (912,000 B); 1,118,720 B pinned in total.
- Stream buffer 1,627,136 B. PI chunk size 128 KiB.
- Scan: CPU fp16 in L0, L1, L2 and L4; CPU fp32 in L5 and L6. Both attention
  layers run on the CPU.
- Utilization: PI 0.996, RSP 0.720 (compute 0.720, waiting on PI 0.000), CPU
  0.603, SP-DMA 0.145.
- **Critical path:** PI-bound. The stream is 17,243,000 B, or 0.886 s at the
  MEASURED-PHYS 19.47 MB/s. RSP GEMV compute is 0.641 s and the CPU chain
  0.249 s, so the serial chain is nearly balanced with PI. **Binding constraint:
  RAM.** Every byte given to the stream buffer, which keeps the PI running
  through CPU phases and pinned-GEMV phases, is a byte that cannot be pinned.

## Sensitivity: low / central / high cost sets

The ANALYTIC terms carry (low, central, high) ranges; each column is a separate
solve of the same variant.

| Case | @low | @central | @high |
|---|---|---|---|
| A as-is, strict | 1.2093 (bound 1.0667, 11.8 %) | **1.3827** (OPTIMAL) | 1.7414 (bound 1.6834, 3.3 %) |
| B contract-opt | 0.8372 (bound 0.7829, 6.5 %) | **0.8893** (bound 0.8609, 3.2 %) | **1.1736** (OPTIMAL) |
| C full-opt | 0.8438 (bound 0.7829, 7.2 %) | 0.9000 (bound 0.8557, 4.9 %) | **1.1736** (OPTIMAL) |

- The B spread is +0.336 s (+40 %) from low to high. The schedule is sensitive
  to the ANALYTIC CPU terms, not to the PI rate (which is MEASURED-PHYS and
  fixed).
- At @high the CPU scan is 747 ms/token with FP16 state and 598 ms with FP32
  state; RSP GEMV is 0.738 s. The optimum switches to CPU FP32 scan and CPU
  attention, and B, C and C-no_rsp_scan all reach the same OPTIMAL 1.1736 s.
- At @low the optimum uses CPU FP16 scan everywhere and the PI is saturated at
  1.000.

## Leave-one-out levers (from C_full_opt, central)

Deltas are incumbent-to-incumbent against C_full_opt 0.9000 s; C itself has a
4.9 % gap, so treat small deltas as search-limited. The bound column is the
stronger statement where the gap is small.

| Variant | s/token | bound | gap | Δ vs C | reading |
|---|---|---|---|---|---|
| C-no_pipelining | 1.1138 | 1.1068 | 0.63 % | +0.214 | Pipelining is the largest single lever; the bound is nearly tight. |
| C-stage256K (256 KiB buffer, 64 KiB chunks) | 1.0477 | 0.9220 | 12.0 % | +0.148 | A small stage costs ~0.15 s of incumbent; the bound is weaker. |
| C-ledger_pins | INFEASIBLE | — | — | — | The ledger's 5 pins + CPU16 state + the minimum 2×128 KiB buffer need 7,749,464 B, over the strict 7,597,480 B budget by 151,984 B. |
| C-no_pins | 0.9433 | 0.9433 | 0 % (OPTIMAL) | +0.043 | Pins are worth 0.054–0.082 s versus B (0.9433 OPTIMAL vs B 0.8893 with bound 0.8609). |
| C_budget8MiB | 0.9048 | 0.8505 | 6.0 % | +0.005 | Search-limited; does not refute the analytic pin value. |
| C_budget+512K | 0.8834 | 0.8522 | 3.5 % | −0.017 | Consistent with the analytic −26 ms for 0.5 MiB at 19.47 MB/s. |
| C_chunk64K | 0.9489 | 0.8513 | 10.3 % | +0.049 | 64 KiB chunks cost ~0.05 s of incumbent; 128 KiB is better. |
| C-no_rsp_scan | 0.8904 | 0.8568 | 3.8 % | −0.010 | Allowing RSP scan/attention gives no gain at central costs. |
| C-no_rsp_scan@high | 1.1736 | 1.1736 | 0 % (OPTIMAL) | 0.000 vs C@high | Zero even at the high CPU-scan estimate. |

## Lever conclusions

1. **Pipelining + large stream buffer + re-chosen pins: −0.49 s** (1.3827 →
   0.8893). Class: SIM-CPSAT. Inputs are the MEASURED-PHYS PI rate, the
   measured-calibrated RSP GEMV prediction, and ANALYTIC CPU terms. The
   leave-one-out split is now measured: pipelining ≈ −0.21 s, the 256 KiB stage
   ≈ −0.15 s, and pins ≈ −0.05 s (the three overlap, so they do not add
   linearly).
2. **Pinning, i.e. removing PI bytes: about −51 ms per MiB pinned** while
   PI-bound (1 / 19.47 MB/s). Class: ANALYTIC on a MEASURED-PHYS rate. The
   no-pins OPTIMAL (0.9433) versus B (0.8893, bound 0.8609) gives 0.054–0.082 s
   for 1.12 MB pinned, or 48–73 ms/MiB: consistent. The 8 MiB budget versus the
   strict budget is worth −0.019 s in the as-is configuration (1.3827 → 1.3640,
   SIM-CPSAT, gap 2 %). C_budget+512K gives −0.017 s, consistent with the
   analytic −26 ms; C_budget8MiB is search-limited and does not refute it.
3. **RSP INT16 scan and RSP attention: ≈ 0 at central and at high costs.** At
   central, C-no_rsp_scan (0.8904) is no worse than C (0.9000). At high, B, C
   and C-no_rsp_scan are all OPTIMAL at 1.1736 s; the optimum uses CPU FP32 scan
   because RSP GEMV is the bottleneck, so moving the scan to the RSP only adds
   work to the critical resource. Quality risk remains: INT16 state for Pebble
   is unmeasured.
4. **Chunk size:** 128 KiB beats 64 KiB by ~0.05 s of incumbent (0.8893/0.9000
   versus 0.9489); the 64 KiB bound (0.8513) is slightly better, so the true
   cost may be smaller than the incumbent delta.
5. **Ledger pins do not fit the strict budget.** The ledger's five pinned
   matrices total 3,277,120 B. With CPU16 state (1,867,776 B), fixed RAM
   (2,342,424 B) and the minimum double buffer (262,144 B at 128 KiB chunks),
   the total is 7,749,464 B, 151,984 B over the strict 7,597,480 B. Even 64 KiB
   chunks (131,072 B minimum) leave it 20,912 B over. The ledger pin set needs
   the 8 MiB budget.

## Comparison with the ledger figure of 0.761 s

- The ledger is a PI-only floor. It leaves out CPU work (about 0.55 s/token
  serial at central cost) and RSP GEMV (0.641 s), and it leaves out their
  dependency chain with the stream.
- It assumes the 8 MiB budget with a 256 KiB stage. The strict 7,597,480 B
  budget removes about 791 KB of pin capacity.
- It charges KV and conv bytes to the PI (+19.6 ms), which is a convention, not
  a physical cost.
- With the tile layout, the streamed bytes include the scales (18,361,720 B in
  total, or 0.943 s if all of it streams).
- **Net effect:** compute is mostly hidden only once pipelining and a large
  buffer are in place, and the remaining gap (0.889 versus 0.761) is RAM. The
  pins the ledger assumed do not fit alongside the buffer needed to keep the PI
  busy.

## Inputs and evidence

Every term is defined in the `TERMS` table in the script, with file:line
citations. The main ones:

- **MEASURED-PHYS:** the PI rate 19,467,979 B/s (ledger), and the RSP GEMV cycle
  model (`rsp_gemv_prediction.real.json`, 76.875/101.875/100.875 cycles per
  row-group for 4/5/6-bit).
- **Measured CPU calibrations:** `cpu_whole_numerics_calibration.json`,
  `sampler_calibration.json`, `softmax_weight_calibration.json`,
  `cpu_numerics_stream_calibration.json`.
- **ANALYTIC (with ± ranges in the script):** CPU scan cycles per element, conv,
  Q10, ISR, RSP scan and attention kernels, and the cost of the pipelining sync
  mechanism.
- **Not priced:** consumer-side pipelining.

The manifest check passed against
`~/T64-build/pebble-work-20261201/pack.base.gptq.manifest.json` (geometry, bits,
code and scale bytes for all 21 matrices). The `rsp_gemv_prediction.real.json`
file was lost in the ~12:29 wipe of mac.local `~/T64-build`; the script's
internal RSP total-cycle check (39,936,068) still passes.

## CP-SAT formulation (summary)

- Three unrolled token copies at period T, with one NoOverlap per resource: CPU,
  RSP, PI and SP-DMA.
- A cumulative stream buffer whose capacity is a variable, under a joint RAM
  knapsack: pins + buffer + KV/state/scratch ≤ budget.
- Optional intervals for each pin and for CPU-versus-RSP placement. PI chunk
  windows lie in [−T, end of the GEMV], and the RSP GEMV can stretch while it
  waits on chunks.
- Redundant busy ≤ T bounds per resource.
- Details are in the `solve()` docstring and code.

## Reproduction

```
rsync scripts/pebble_cpsat_token_schedule.py mac.local:~/T64-build/cpsat-pebble-20261201/
ssh mac.local 'cd ~/T64-build/cpsat-pebble-20261201 && nice -n 10 venv/bin/python -u pebble_cpsat_token_schedule.py \
  --manifest /Users/tech/T64-build/pebble-work-20261201/pack.base.gptq.manifest.json \
  --time-limit 180 --workers 11 --out out.json'
```

Use `--only NAME` for one variant. Run variants one at a time: parallel runs on
the shared host degraded the incumbents. The serial reruns in this note used
`--only` with one solver process (11 workers) at a time.

## Open items

- The quality of the RSP INT16 scan still needs measuring.
- C_full_opt is search-limited at 4.9 % gap; a longer run could close it, but C
  cannot beat B's 0.8893 s.
- Consumer-side pipelining is not priced.
