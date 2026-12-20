# N1 CPU-overlap and 8.9–9.9 ms/token verdict (offline)

Path key: planner, `opus-peer`, `sc64`, and `cache-layout` paths are relative to `/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/`; `nano/` paths are relative to `/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/review-20261220/`; `repo/` paths are relative to `/Volumes/sNVM/workspaces/Tensor64/repo/`.

## Verdict

**The 8.9–9.9 ms/token claim is not supported for the current 32x3 schedules.** The README's 8.9/9.9/9.7 ms figures are for the 24x3/24x4/48x3 **low-cost-case** CPU serial-work bound and explicitly say the real trace is missing (`unified-planner-20261217/README.md:27-36,56-58`). They are not a measured 32x3 cap.

For the addressed 32x3 plans, the planner's own CPU operation durations sum to:

| Quantity | Primary console19 plan | Secondary measured plan | Status |
|---|---:|---:|---|
| 15 selects | 15 × 398 = **5,970 us** | 15 × 281 = **4,215 us** | planner durations, not hardware measurements |
| filter + gate + join + sample + embed | **7,040 us** | **5,789 us** | planner durations |
| `ngram.keys` | **53 us** | **53 us** | planner duration |
| **All CPU ops** | **13,063 us = 13.063 ms** | **10,057 us = 10.057 ms** | already above 9.9 ms |
| SD operation (CPU and PI held) | 6,525 us | 6,848 us | planner duration; not CPU compute |
| RSP launch CPU holds | 6,800 us / 536 holds | 0 encoded | addressed-plan fields; omitted by exported schedules |
| Load issue CPU time | 2,880 us (576 × 5) | 6,347 us (577 × 11) | planner issue model |
| **CPU busy union, including the above** | **29,268 us** | **23,252 us** | model arithmetic, not a measured busy time |

The primary six requester-named categories total 13,010 us; `ngram.keys` brings the CPU-op total to 13,063 us. These are CPU-work sums, **not** the approximately 509 ms end-to-end token time. The planner itself labels its costs as scenarios, not console measurements (`unified-planner-20261217/problem.py:4-6`). The full plan summaries are in `nano/full_schedule_audit.out:3-28,53-79`.

## 1. Schedule dependencies, resources, and overlap windows

### Addressed plans (planned starts)

The independent addressed-plan checker found **zero explicit dependency violations, zero same-resource overlaps, zero address errors, and zero flex errors at the planned starts** for both plans. It included RSP CPU launch holds and load issue intervals. RAM peaks were 5,990,776 / 6,024,416 bytes (primary) and 6,002,112 / 6,060,320 bytes (secondary). See `nano/full_schedule_audit.out:18-28,69-79`; the corresponding semantics are in `unified-planner-20261217/check.py:44-61,62-88,90-125`.

This is a structural/model result, not proof of hardware overlap. The per-node results below are interval calculations from the JSON plans; they are model calculations, not stopwatch or console measurements.

### Window definition and counterexamples

For each CPU/SD node, I calculated the longest contiguous busy run of RSP, PI, their intersection (`both`), and their union (`either`) within the node interval. A deficit below means `node duration - longest either run`; it is a geometric window result, not a claim that the hardware requires one uninterrupted window. All rows, including `both` and prefix runs, are in `nano/primary-full-windows.csv:2-23` and `nano/secondary-full-windows.csv:2-23`.

Nodes **not** listed here have a full continuous RSP-or-PI union run. Thus the table lists every node that does not have that union coverage:

| Plan / node | Duration us | Longest RSP us | Longest PI us | Longest either us | Deficit us |
|---|---:|---:|---:|---:|---:|
| primary `embed` | 571 | 0 | 0 | 0 | 571 |
| primary `ngram.filter` | 1,069 | 0 | 1,026 | 1,026 | 43 |
| primary `ngram.gate` | 2,138 | 0 | 610 | 610 | 1,528 |
| primary `A1.select` | 398 | 0 | 218 | 218 | 180 |
| primary `B1.select` | 398 | 0 | 0 | 0 | 398 |
| primary `C1.select` | 398 | 0 | 166 | 166 | 232 |
| primary `D1.select` | 398 | 0 | 130 | 130 | 268 |
| primary `A2.select` | 398 | 0 | 0 | 0 | 398 |
| primary `B2.select` | 398 | 0 | 148 | 148 | 250 |
| primary `C2.select` | 398 | 0 | 148 | 148 | 250 |
| primary `D2.select` | 398 | 0 | 150 | 150 | 248 |
| primary `A3.select` | 398 | 0 | 34 | 34 | 364 |
| primary `B3.select` | 398 | 0 | 212 | 212 | 186 |
| primary `C3.select` | 398 | 0 | 320 | 320 | 78 |
| primary `D3.select` | 398 | 0 | 166 | 166 | 232 |
| primary `join` | 2,108 | 0 | 0 | 0 | 2,108 |
| primary `sample` | 1,154 | 0 | 0 | 0 | 1,154 |
| secondary `embed` | 571 | 0 | 0 | 0 | 571 |
| secondary `ngram.filter` | 1,069 | 0 | 411 | 411 | 658 |
| secondary `ngram.gate` | 2,138 | 0 | 588 | 588 | 1,550 |
| secondary `D2.select` | 281 | 186 | 0 | 186 | 95 |
| secondary `sample` | 1,068 | 0 | 260 | 260 | 808 |

Consequently, the artifacts do **not** support a blanket statement that every CPU node is hidden by RSP/PI. In particular, primary `B1.select`, `A2.select`, `join`, and `sample` have no RSP/PI busy interval during their planned node interval. Simultaneous RSP-and-PI coverage is narrower still: for example, primary `ngram.sd` has only 1,475 us of the longest simultaneous run out of 6,525 us, and primary `E2.select` has 258 us out of 398 us (`both` columns in the CSVs).

### Exported-schedule counterexample

The addressed primary plan is legal at its planned starts, but its **exported fixed-order replay is not launch-hold complete**. `dag.py` constructs nodes from `unit` only and ignores `o['cpu']` (`opus-peer-20261218/dag.py:29-42,187-190`), whereas `check.py` adds a CPU interval `[start,start+cpu)` for every such hold (`unified-planner-20261217/check.py:44-50`).

Restoring those addressed-plan holds at the exported replay starts gives **115 adjacent CPU overlap pairs (123 pairwise overlaps)**. The first concrete example is:

- replay `stem0.Q.0` starts at 571 us and has a 10 us launch hold, CPU `[571,581)`;
- replay load `stem1.U.3` issues on CPU `[571,576)`;
- replay `ngram.keys` runs CPU `[576,629)`.

At the addressed planned starts, the same sequence is instead launch `[571,581)`, load issue `[581,586)`, and `ngram.keys` `[586,639)`, with no overlap. The exported replay ends at 508,762 us versus the addressed planned 509,135 us. Evidence: `nano/exported_replay_audit.out:5-14,15-43,122-124`; exporter omission: `opus-peer-20261218/dag.py:29-42`.

The exported replay also violates late-flex swap spacing: **13 primary** and **8 secondary** failures. For example, secondary `A2.shared` has next RSP start 202,298 us but requires 202,325 us (`nano/exported_replay_audit.out:89-119,131-145`; rule at `unified-planner-20261217/check.py:67-70`). The secondary addressed plan also lacks `plan.cart`, so the current validator's `require_addr=True` cartridge check cannot pass it (`check.py:71-81`). These are replay/artifact findings, not evidence that the addressed primary planned starts have dependency violations.

## 2. Replay stress results (model estimates, not hardware measurements)

`replay_audit.py` uses the exported schedules. It doubles all CPU-node durations for `cpu_x2`, sets every select to 600 or 1,000 us for the select scenarios, and sets `join` to 3,000 us for the join scenario. Deltas are relative to that case's baseline replay. The overlap counts are the script's limited exported-graph model; they do not include the addressed launch holds and therefore are not full resource validation.

| Plan / scenario | Replay end ms | Delta ms | Planned-start dependency violations | Planned-start resource overlaps |
|---|---:|---:|---:|---:|
| primary baseline | 508.762 | 0.000 | 0 | 0 |
| primary CPU x2 | 520.597 | +11.835 | 41 | 19 |
| primary selects 600 us | 511.186 | +2.424 | 28 | 14 |
| primary selects 1,000 us | 516.209 | +7.447 | 30 | 15 |
| primary join 3,000 us | 509.654 | +0.892 | 2 | 1 |
| secondary baseline | 502.328 | 0.000 | 0 | 0 |
| secondary CPU x2 | 512.186 | +9.858 | 42 | 20 |
| secondary selects 600 us | 506.967 | +4.639 | 30 | 15 |
| secondary selects 1,000 us | 512.967 | +10.639 | 30 | 15 |
| secondary join 3,000 us | 504.385 | +2.057 | 3 | 1 |

Evidence: `nano/replay_audit.out:2,25-33,35,58-66`. The primary baseline's planned end is 509.135 ms; its replay end is 373 us earlier, which is another reason not to treat the exported replay as the addressed plan.

## 3. VR4300 cycle cost: what can and cannot be estimated

**I could not make defensible actual per-node VR4300 cycle estimates for the scheduled CPU routines.** The CPU entries in `kernel-args.json` are TODO specifications, and the executor uses busy-wait stand-ins rather than the real C functions (`unified-planner-20261217/kernel-args-20261219/kernel-args.json:8064-8240`; `sc64/ladder/skel/skel.c:170-176`). No target MIPS instruction trace or real CPU implementation was available. Host execution is functional evidence only, not VR4300 timing.

The clock conversion itself is exact arithmetic, **not a measurement of routine cost**: at 93.75 MHz, 1 us = 93.75 CPU cycles and 1 ms = 93,750 cycles. The documented COP0 Count rate is 46.875 ticks/us, half the CPU rate, so one Count tick corresponds to two CPU cycles (`repo/docs/ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md:30-35`; tick convention at `kernel-args.json:29`).

For reference only, the planner's rounded microsecond durations convert as follows. Fractional cycles result from converting rounded microseconds; these are **cycle-equivalents, not measured cycle counts**.

| Node | Primary duration us / cycle-equivalent | Secondary duration us / cycle-equivalent |
|---|---:|---:|
| `embed` | 571 / 53,531.25 | 571 / 53,531.25 |
| `ngram.keys` | 53 / 4,968.75 | 53 / 4,968.75 |
| `ngram.filter` | 1,069 / 100,218.75 | 1,069 / 100,218.75 |
| `ngram.gate` | 2,138 / 200,437.5 | 2,138 / 200,437.5 |
| each select | 398 / 37,312.5 | 281 / 26,343.75 |
| `join` | 2,108 / 197,625 | 943 / 88,406.25 |
| `sample` | 1,154 / 108,187.5 | 1,068 / 100,125 |
| `ngram.sd` (not CPU compute) | 6,525 / 611,718.75 | 6,848 / 642,000 |

The total CPU-op cycle-equivalents are 1,224,656.25 (primary) and 942,843.75 (secondary), again just the clock conversion of the planner durations.

The available headers do provide exact loop counts and parametric models, but not target cycle counts:

- **Select:** 256 item iterations, 32 output iterations, and 31 sift calls; heap insertion/sift loops can break early and are score-dependent (`repo/tools/n1_pipeline/n1_select.h:35-43,52-83`). A model is `C = 256*c_item + 32*c_out + 31*c_sift + C_heap(data)`, with no fixed `C_heap` from the artifacts.
- **Bands:** one complete 2,048-word state has 2,048 word iterations, 8,192 byte iterations, and 65,536 CRC-bit iterations (`repo/tools/n1_pipeline/n1_bands.h:25-46,51-55`; eight 256-word chunks in `repo/tools/n1_pipeline/check_bands.c:18-22`). Thus `C = 2048*c_word + 8192*c_byte + 65536*c_bit + C_other`, and `t_ms = C/93750`. The bit-loop term alone is `65536*c_bit` cycles (`0.6990507*c_bit` ms); `c_bit` includes target loop overhead and any stalls and is unknown.
- **Filter:** each bank has 32 `k` iterations and four inner `d` iterations, hence 128 inner multiply/add pairs and 32 output multiplies per bank. Eight banks have 1,024 inner pairs and 2,304 total FP multiply/add operations per row including output scaling (`repo/tools/n1_pipeline/n1_filter.h:14-28`). The number of rows and target FPU/memory stall costs are not specified.
- **Embed, keys, gate, join, and sample:** no corresponding real C implementation exists in the audited scheduler artifacts, so no source-loop cycle estimate can be made.

A real node cost would need `C_instruction + C_FPU_stall + sum(memory_misses * penalty)`. Uncached-RDRAM and dcache/Icache effects cannot be assigned numerical penalties from these files. The cache report's 48/40/40-cycle penalties are explicitly **assumed Ares estimates, not console-calibrated**, and its synthetic stream is not a real N1 trace (`cache-layout-20261217/N1-CACHE-20261218/RESULT.md:3,10-17,43-50`). Its 4.29 ms post-placement cache cost is therefore not a measured correction to the planner budget.

## 4. Host differential test and counterexample search

The actual `n1_select.h`/`n1_bands.h` headers were compiled for the host and compared with an independent stable reference sort and CRC/argmax reference:

- **317 rows, 80,835 split checks, 0 failures** (`nano/host_diff_test.out:1`).
- The ASan/UBSan build also reported the same result (`nano/host_diff_sanitize.out:1`).
- Coverage included directed/random finite binary32 rows, every split on each row, 128+128 splitting, ties, signed zeros, subnormals, five directed band fixtures, and nonfinite rejection at all 256 positions (`nano/host_diff_test.c:39-53,94-163`).

**No select/top-32 counterexample was found.** This is not a proof for every possible input. The concrete counterexamples found in this audit are schedule/replay counterexamples described above, not a select ordering mismatch.

## 5. Uncertainty and effect on the current 32x3 schedule

- No console, hardware, credentials, network, or OpenCode intake access was used. Physical FPU stalls, RDRAM/dcache behavior, actual RSP/PI overlap, and real CPU routine durations could not be measured.
- Calibration rows and planner durations are recorded model inputs, not independent VR4300 measurements. The README also says cache misses are not fed back into CPU times (`unified-planner-20261217/README.md:14`), and the 32x3 coverage notes that no whole 32x3 token has run on the console and the cache trace is for a different program (`unified-planner-20261217/COVERAGE-32x3.md:15-20,24`).
- **Primary current schedule:** the addressed planned starts pass the structural checks, but the exported `sched-*.json` fixed-order replay is not valid once the omitted launch holds are restored (115 adjacent CPU overlaps). The exporter/replay must be made launch-hold aware, and late-flex replay spacing must be addressed, before calling this schedule validated.
- **Secondary current schedule:** the exported replay has eight late-flex spacing failures and lacks the cartridge map required by the current full validator. It is not a fully validated current schedule either.
- The supported conclusion is therefore: **the 8.9–9.9 ms/token claim fails as a 32x3 planner-budget claim, the blanket per-node overlap claim is false for the tabulated windows, and actual VR4300 timing remains unverified.**

Author: nano (model nano/localai/nano), session ID ses_d6d729e2affe3zwroIWNkWuKby.
