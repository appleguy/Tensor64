# Pebble-25M per-token schedule on N64: CP-SAT with RSP GEMV v2 (2026-12-01)

Status: **complete for the schedule study, v2 kernel**. This revision replaces the
v1-kernel numbers in the same file. The earlier headline **0.8893 s/token is
superseded**: v1 charged an RSP GEMV that is not valid RSP code. Every variant
below ran serially on mac.local under `nice -n 10`, one solver at a time,
11 workers. Every number is SIM-CPSAT over MEASURED-PHYS + ANALYTIC + SIM-PIPE
inputs; none is a console measurement.

Script: `scripts/pebble_cpsat_token_schedule.py` (OR-Tools 10.0.0 CP-SAT,
`--kernel v2` by default). Runs live in `~/T64-build/cpsat-pebble-20261201`.

## 1. What changed: v1 versus v2 kernel

| item | v1 (T64TIL02) | v2 (T64TIL03) | source |
|---|---:|---:|---|
| RSP GEMV cycles/token | 39,936,068 | **8,095,872** | SIM-PIPE, `predict_pebble_rsp_gemv.py --kernel v2` |
| RSP GEMV at 62.5 MHz | 0.6390 s | **0.1295 s** | SIM-PIPE |
| cycles per row-group, 4/5/6-bit | 76.875 / 101.875 / 100.875 | 14.6094 / 21.1094 / 20.1094 | SIM-PIPE |
| quantized tile bytes | 18,361,720 | 18,374,720 | ANALYTIC byte count |
| pad for the last short block | — | **+13,000 B** | SIM-PIPE, T64TIL03 |
| B central s/token | 0.8893 | **0.8444** | SIM-CPSAT |
| B central LP bound | 0.8609 | **0.7842** | SIM-CPSAT |

The RSP GEMV falls by 4.93×, but the schedule only improves by 45 ms/token
(5.0 %), because the GEMV was never the wall once the stream was pipelined: the
PI byte stream is. In v1 the RSP GEMV was 72 % of the period; in v2 it is
15 %. The solver's terms add a per-matrix coefficient prologue (K x 4 RSP
cycles) on top of the loop count above: 0.6407 s for v1 and 0.1313 s for v2, a
1.7-1.8 ms/token difference that changes no conclusion.

Script checks (`verify_inputs`): the per-matrix v2 cycle sum asserts to
8,095,872 ± 1 cycle, and the padding asserts to exactly 13,000 B
(5 × 2,100 B on the 2,707-row 5-bit `in_proj` matrices + 2,500 B on the 6-bit
`blocks.6.mixer.in_proj`). No other matrix has a short last block.

## 2. Headline (v2)

| Case | s/token | tok/s | CP-SAT lower bound | gap | run |
|---|---|---|---|---|---|
| As-is: no pipelining, 256 KiB stage, CPU fp16 scan, strict budget | 1.2859 | 0.778 | 0.8315 | 35.3 % | serial-v2b |
| **B contract-opt: pipelining, free buffer, free pins, CPU scan, CPU attention** | **0.8444** | **1.184** | 0.7842 | 7.13 % | opt-B2 |
| C full-opt: B plus RSP INT16 scan and RSP attention allowed | 0.8510 | 1.175 | 0.7835 | 7.93 % | opt-C2-central |
| Ledger PI floor (`ULTRA_DECISION_LEDGER`) | 0.7613 | 1.314 | n/a | n/a | analytic, reproduced |

The best evidenced schedule is **0.8444 s/token (1.184 tok/s)**, PI-saturated
(PI util 1.000). Its proven lower bound is 0.7842 s. C is a superset of B, so
the C optimum is at most B's; C's 0.8510 incumbent is worse only because its
hint seeded RSP attention and the 180 s search did not walk back.

Feasibility brackets from fixed-T probes (60–120 s each) say the incumbent is
not far off: the same model is INFEASIBLE at 0.8100 s and returns UNKNOWN at
0.83 and 0.85 without a warm start, so B's true optimum lies in
**(0.8100, 0.8444]**.

## 3. Optimal schedule (B, 0.8444 s)

- Pinned matrices: `blocks.3.wqkv.weight` (912,000 B) and `wte.weight`
  (1,024,000 B); 1,936,000 B pinned in total.
- Stream buffer 1,451,008 B (11.07 chunks of 128 KiB).
- RAM 7,597,208 B of the strict 7,597,480 B (272 B slack). The solver spends
  the whole budget: pins and buffer trade one-for-one.
- Scan CPU fp16 in every one of the six Mamba layers; both attention layers on
  the CPU.
- Utilization: **PI 1.000**, CPU 0.658, RSP 0.434 (compute 0.155, waiting on PI
  0.279), SP-DMA 0.152.
- **Critical path: PI.** The stream is 16,438,720 B, and
  16,438,720 / 19,467,979 B/s = 0.8444 s, the period to the millisecond. The CPU
  serial chain is 0.476 s and the RSP GEMV 0.131 s; the RSP spends 0.235 s
  stalled on PI chunks. **Binding constraint: the PI byte rate, with the RAM
  budget capping how many bytes may leave the stream.**

## 4. Sensitivity: low / central / high cost sets

Each column is a separate solve of the same variant with the ANALYTIC terms at
their low, central or high end.

| Case | @low | @central | @high |
|---|---|---|---|
| A as-is | 1.1421 (bound 0.7836, 31.4 %) | 1.2859 (0.8315, 35.3 %) | 1.6544 (1.2105, 26.8 %) |
| B contract-opt | 0.8430 (0.7835, 7.05 %) | **0.8444** (0.7842, 7.13 %) | **1.0839** (0.9048, 16.5 %) |
| C full-opt | 0.8217 (0.7835, 4.65 %) | 0.8510 (0.7835, 7.93 %) | 1.1218 (0.8529, 24.0 %) |

- **@central and @low are PI-bound** (PI util 1.000 / 1.000). The spread from
  @low to @central is 1.4 ms: the PI rate is MEASURED-PHYS and does not move
  with the cost set, and pins absorb the difference.
- **@high is CPU-bound.** B@high streams all 18,374,720 B (no pins fit once the
  747 ms FP16 scan and the 3.08 MB buffer are in), yet PI util is only 0.871.
  CPU util is 0.845, i.e. 0.916 s of CPU work, and the LP bound 0.9048 s is
  essentially that CPU chain (ANALYTIC sum 0.909 s at high with the schedule's
  cpu32-at-L0 choice). The incumbent is 16.5 % above it: search-limited.
- A is search-limited at every cost set (26–35 % gap). Its fixed-T probes give
  a bracket instead: INFEASIBLE at 1.1000 s, UNKNOWN at 1.15, 1.20 and 1.25 s.

## 5. Leave-one-out levers (v2, central)

Deltas are against **B 0.8444 s**. Re-solved at v2 where the lever touches the
PI stream; the remaining v1 rows are kept for reference and marked.

| Variant | s/token | bound | gap | Δ vs B | reading |
|---|---|---|---|---|---|
| C-no_pins | 0.9440 | 0.9440 | 0 % (OPTIMAL) | +0.100 | Pins are worth their exact PI time: 1,936,000 B / 19.47 MB/s = 0.099 s. Without them the whole 18,374,720 B streams, 0.9438 s, and the solver lands 0.2 ms above that floor. |
| C-no_pipelining | 0.9078 | 0.7837 | 13.7 % | +0.063 | Pipelining is now worth a third of what it was at v1 (+0.214). With the GEMV cheap, the RSP has slack, so only the PI overlap matters. |
| C-stage256K | 1.1503 | 0.7839 | 31.9 % | +0.306 | A 256 KiB stage starves the PI (util 0.683). At v2 this is the single largest lever: the stage is what keeps 16.4 MB of stream flowing under 0.84 s of CPU and RSP work. |
| C_budget+512K | 1.0068 | 0.7566 | 24.9 % | +0.162 | Search-limited incumbent. The bound is the useful part: +512 KiB moves it 0.7842 → 0.7566, −27.6 ms, matching the analytic 512 KiB / 19.47 MB/s = 26.9 ms. |
| C-ledger_pins | INFEASIBLE | — | — | — | Kernel-independent RAM arithmetic (below). Not re-run. |
| C-no_rsp_scan (v1) | 0.8904 | 0.8568 | 3.8 % | — | v1 only. At central, RSP scan/attention are still no gain; the v2 PI-bound optimum agrees (CPU scan, CPU attention). |
| C_chunk64K (v1) | 0.9489 | 0.8513 | 10.3 % | — | v1 only. 128 KiB chunks remain the choice. |
| C_budget8MiB (v1) | 0.9048 | 0.8505 | 6.0 % | — | v1 only, search-limited. |

**The ledger pin set does not fit the strict budget**, at either kernel: five
pinned matrices 3,277,120 B (none of them padded under T64TIL03) + CPU16 state
1,867,776 B + fixed RAM 2,342,424 B + the minimum 2 × 128 KiB buffer 262,144 B =
7,749,464 B, over the 7,597,480 B strict budget by 151,984 B; with 64 KiB chunks
(131,072 B) it is 20,912 B over. The ledger's 0.7613 s needs the 8 MiB budget.

## 6. Lever conclusions (v2)

1. **Pinning, i.e. removing PI bytes: 51.4 ms per MB pinned** (53.9 ms/MiB,
   1 / 19.47 MB/s) while PI-bound. Class: ANALYTIC on a MEASURED-PHYS rate. The
   no-pins OPTIMAL confirms it end-to-end: 0.100 s for 1.94 MB pinned, and the
   all-stream floor reproduced to 0.2 ms.
2. **Pipelining plus a large stage is what exposes the PI.** With no
   pipelining, +0.063 s; with a 256 KiB stage, +0.306 s. Neither costs RAM
   directly except through the buffer.
3. **The RSP GEMV is no longer a design driver.** 0.131 s of a 0.844 s period,
   and it hides behind PI waits. RSP scan and RSP attention stay optional
   (quality risk: INT16 state and no Pebble RSP attention kernel).
4. **The budget is the real knob.** Everything the schedule wants — pins to cut
   streamed bytes, a stage deep enough to cover CPU and RSP bursts — is charged
   against 7,597,480 B. The LP bound falls 27.6 ms per extra 512 KiB.
5. **A (as-is) does not become fast for free.** Without pipelining and with a
   256 KiB stage it is 1.2859 s even with the v2 kernel: −0.097 s versus v1,
   because its period is a serial sum, not a PI stream.

## 7. Comparison with the ledger figure of 0.761 s

- The ledger is a PI-only floor. It leaves out CPU work (0.554 s/token serial at
  central cost) and RSP GEMV (0.131 s), and it leaves out their dependency chain
  with the stream.
- It assumes the 8 MiB budget with a 256 KiB stage. The strict 7,597,480 B
  budget removes about 791 KB of pin capacity, and the ledger pin set needs
  8 MiB.
- It charges KV and conv bytes to the PI (+19.6 ms), which is a convention, not
  a physical cost.
- With the T64TIL03 layout the streamed bytes are 18,374,720 B in total, or
  0.9438 s if all of it streams.
- **Net effect:** the v2 schedule closes the compute half of the gap. 0.8444
  versus 0.7613 is now 0.083 s of PI bytes, and every byte of it is RAM: the
  pins the ledger assumed do not fit alongside the buffer needed to keep the PI
  busy.

## 8. Inputs and evidence

Every term is defined in the `TERMS` table in the script, with file:line
citations. The main ones:

- **MEASURED-PHYS:** the PI rate 19,467,979 B/s (ledger).
- **SIM-PIPE:** the v2 RSP GEMV cycle model, 8,095,872 cycles/token
  (`docs/research_notes/2026-12-01_pebble25_rsp_gemv_superopt.md`, commit
  `c5e8e15b4`; `predict_pebble_rsp_gemv.py --kernel v2`). The v1 per-row-group
  cycles (76.875/101.875/100.875) reproduce the lost
  `rsp_gemv_prediction.real.json` and are kept only for the comparison table.
- **Measured CPU calibrations:** `cpu_whole_numerics_calibration.json`,
  `sampler_calibration.json`, `softmax_weight_calibration.json`,
  `cpu_numerics_stream_calibration.json`.
- **ANALYTIC (with ± ranges in the script):** CPU scan cycles per element, conv,
  Q10, ISR, RSP scan and attention kernels, and the cost of the pipelining sync
  mechanism.
- **Not priced:** consumer-side pipelining.

The manifest check passed against
`~/T64-build/pebble-work-20261201/pack.base.gptq.manifest.json` (geometry, bits,
code and scale bytes for all 21 matrices). T64TIL03 tile sizes are computed from
the same geometry; the +13,000 B pad is asserted as a total and the per-matrix
deltas are all zero except the six short-block `in_proj` matrices.

## 9. CP-SAT formulation (summary)

- Three unrolled token copies at period T, with one NoOverlap per resource: CPU,
  RSP, PI and SP-DMA.
- A cumulative stream buffer whose capacity is a variable, under a joint RAM
  knapsack: pins + buffer + KV/state/scratch ≤ budget.
- Optional intervals for each pin and for CPU-versus-RSP placement. PI chunk
  windows lie in [−T, end of the GEMV], and the RSP GEMV can stretch while it
  waits on chunks.
- Redundant busy ≤ T bounds per resource.
- Details are in the `solve()` docstring and code.

## 10. Reproduction

```
rsync scripts/pebble_cpsat_token_schedule.py mac.local:~/T64-build/cpsat-pebble-20261201/
ssh mac.local 'cd ~/T64-build/cpsat-pebble-20261201 && nice -n 10 venv/bin/python -u pebble_cpsat_token_schedule.py \
  --kernel v2 \
  --manifest /Users/tech/T64-build/pebble-work-20261201/pack.base.gptq.manifest.json \
  --time-limit 180 --workers 11 --out out.json'
```

The headline run needed a warm start, because the plain 180 s search stalls
(A returns UNKNOWN at 180 s even though a fixed-T probe solves in 12 s):

```
# 1. pin T at a feasible value and dump the variable assignment (40 s)
... --only B_contract_opt --fixed-t 856200 --dump-hint seed.json
# 2. spend the RAM on pins instead of buffer at a lower T (90 s)
... --only C_full_opt --fixed-t 851000 --load-hint seed.json --dump-hint c851.json
# 3. optimize B from that assignment: 0.8444 s in 180 s
... --only B_contract_opt --load-hint c851.json --time-limit 180
# 4. bracket the incumbent
... --only B_contract_opt --fixed-t 810000   # INFEASIBLE
```

Use `--only NAME` for one variant; run variants one at a time (parallel runs on
the shared host degrade the incumbents). `--hint-from`/`--hint-run` seed
pins/scan/attention from an earlier result JSON; `--dump-hint`/`--load-hint`
carry a full assignment.

## 11. Open items

- B and C are search-limited (7.1 % and 7.9 % gap). A longer or better-seeded
  run could close part of the remaining 60 ms.
- The quality of the RSP INT16 scan still needs measuring; it is worth 0 at the
  central PI-bound optimum, so it is optional rather than urgent.
- The v2 GEMV is SIM-PIPE only: no Ares or console cycle count yet.
- Consumer-side pipelining is not priced.
