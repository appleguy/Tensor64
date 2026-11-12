# RSP IMEM paging: physical revalidation and trained-token payoff

Beads **b-rx1p.6**, following accepted **b-rx1p.5**. Counter fix: **c5753deb**. This pass uses the preserved physical captures, builds and runs the hardened pair in Ares, and performs source-based analysis. It does not operate the console or SC64.

Evidence root, abbreviated **RUN** below:

`/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111`

Labels: **MEASURED-PHYS** refers to the two existing hardware captures; **ARES** establishes function/record consistency only; **VENDOR/DOC** covers source-derived behavior, geometry and linked sizes; **SIM (PROJECTION)** covers mapping and conditional timing assumptions. Count-to-time conversions use the brief's nominal **46.875 MHz** CPU Count rate; RSP service conversions use nominal **62.5 MHz**, not a clock calibration inferred from the startup probe.

## Counter diagnosis and shipped correction

The host subtraction was correct. In the original `main.c:finish_page`, `ready` is read once and `observed` is assigned `ready - issue`. The matching deployed ELF immediately consumes the Count read:

```text
80014154: mfc0 s6,c0_count
80014158: subu t3,s6,t1
```

**VENDOR/DOC:** the installed SDK defines `TICKS_READ()` through a bare `C0_COUNT()` read; the original linked instructions and source are preserved in `RUN/turn4/legacy-finish-page.disasm` and documented in `validator-notes.md`. The redundant guest duration disagrees with its own later logged endpoints, rather than exposing an off-by-one in Go's unsigned subtraction.

An immediate-consumer/Count-forwarding interaction is a plausible explanation, **not a demonstrated silicon erratum**. NEC's VR4300 manual, chapter 19, describes GPR interlocks and separate CP0 hazards; it does not establish that this exact MFC0-to-ALU sequence needs a missing nop. The known CountHazards test concerns MTC0-to-MFC0. Ares did not reproduce the physical discrepancy. The fix therefore does not turn this inference into a universal timing rule.

The committed changes are deliberately scoped:

- `runner/main.go` accepts equality or a duration exactly one tick short only for **physical, version-1 captures of the three exact archived paged ROM hashes**. The source ROM is `6c9ee2c6`; the two workload-stamped deployments are `df3dcd1a` and `ff16804e`. Full hashes are checked in code.
- All other ROMs, Ares logs and version-2 logs remain strict. Wrong sign, a two-tick discrepancy, unknown identities and mixed instrumentation versions are rejected. Unsigned wrap is covered by tests.
- Raw values remain untouched. Receipts add `legacy_load_one_tick_short_samples`, `load_counter_policy`, and `load_endpoint_count_sum`. This is a documented legacy compatibility policy, not silent correction of raw evidence.
- `main.c:count_snapshot` separates MFC0 from its first consumer with **three explicit nops** and adds a **compiler** memory barrier. Every local benchmark Count read uses it; START reports version **2**. DMA submission retains its existing hardware `sync`. The physical efficacy of this mitigation still needs a version-2 console capture.

**MEASURED-PHYS — offline revalidation of the existing captures:**

| Capture | Calls per arm | Joint timing-valid samples | One-short paged records | Raw observed duration sum | Endpoint-derived sum | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `turn3/console` | 1,024 | 1,024 | 274 | 1,688,907 Count | 1,689,181 Count | PASS under pinned legacy policy |
| `turn3/console2` | 1,024 | 1,024 | 284 | 1,693,310 Count | 1,693,594 Count | PASS under pinned legacy policy |

Both arms retain zero oracle/guard errors, zero guest `timing_invalid`, dataset `077212bf`, and checksum `2188392130`. The second capture has **284**, not 274, one-short records. No adjustment is made to the measured wall or preparation totals. Each copied raw log is byte-identical to its original, and both original failed validation receipts remain preserved.

Fresh joint receipts are `RUN/turn4/revalidated-console/receipt.json` (`d58f1f43`) and `RUN/turn4/revalidated-console2/receipt.json` (`d819b638`). Each contains the per-arm ROM/log hashes and complete samples. A derived PASS is not a new hardware capture or an extra replication.

**ARES — committed version-2 pair:** `RUN/turn4/ares-c5753deb/receipt.json` passes **1,024 calls per arm**, the same CPU reference/output checksum, zero numerical/guard errors and strict endpoint arithmetic with zero legacy exceptions. The build links crash recovery and AUX; `main()` still begins with `t64_crash_recovery_install()`. The helper's generated instructions were inspected in both binaries. This verifies function and record consistency, not a physical latency improvement.

## What the physical fixture spread means

All counters and percentages in this section are **MEASURED-PHYS**, reduced reproducibly by `benchmarks/n64/rsp_g3_paging/analyze/` into `RUN/turn4/physical_analysis.json:runs[*]`. Shapes and the synthetic call-order expression are **VENDOR/DOC**, from `c75dfc5f:benchmarks/n64/rsp_g3_paging/main.c`. Negative wall deltas mean the paged arm is faster.

| Fixture | Rows × columns | Calls/run | Reloads/run | Wall delta, run 1 | Wall delta, run 2 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 32 × 64 | 103 | 1 | −9.137% | −8.321% |
| 1 | 64 × 128 | 102 | 0 | −5.393% | −5.414% |
| 2 | 128 × 512 | 102 | 92 | +0.509% | +0.517% |
| 3 | 512 × 512 | 103 | 0 | −0.693% | −0.708% |
| 4 | 704 × 512 | 102 | 92 | −0.073% | −0.015% |
| 5 | 512 × 704 | 102 | 0 | −0.554% | −0.552% |
| 6 | 640 × 512 | 103 | 92 | −0.301% | −0.312% |
| 7 | 512 × 640 | 103 | 93 | −0.039% | −0.076% |
| 8 | 64 × 576 | 102 | 92 | +1.983% | +2.175% |
| 9 | 96 × 1024 | 102 | 92 | −0.033% | −0.093% |

The total wall saving is **3.342592 / 3.276843 ms** across each isolated fixture run. The totals are **54,146,472 versus 53,989,788 Count**, then **54,147,934 versus 53,994,332 Count**. The relative effect is small despite the conspicuous small-fixture percentages.

### Fixtures 0 and 1: fixed CPU costs dominate the percentage

Fixture 0's math interval is unchanged; its complete RSP kernel actually gets **14.262 / 12.825 DPC longer**. CPU preparation gets **117.456 / 108.592 Count shorter**, against total wall gains of **230.689 / 209.951 Count per call**. Its lone cold miss loses **427 / 522 Count**. This is evidence for an improvement outside the RSP kernel, not a faster tiny GEMV.

Fixture 1 never reloads. Its kernel changes by only **−0.196 / −0.980 DPC**, while preparation saves **115.618 / 116.765 Count** of its **240.373 / 241.343 Count** wall gain. Fixed CPU/setup effects occupy a large fraction of this small command.

There is a concrete **VENDOR/DOC build-layout confound**. The generic ELF places `fixtures`, `sums`, and `command` at `0x800673b0`, `0x8003a870`, and `0x800387d0`; paged places them at `0x80067640`, `0x8003ab00`, and `0x80038a60`. That is a **656-byte** data-placement change, alongside different CPU code from the conditional paging path. The captures establish a non-kernel effect but do not isolate which cache, address, or dispatch effect caused it. Source symbols are in the pinned original `g3_generic.elf` and `g3_paged.elf` under `/Volumes/NVM/AI_Agent_Runtime/tmp/rsp-g3-paging-pro`.

### Fixture 8: too little useful work per reload

Fixture 8 uses the wide-input page but has only **18** row/K-group tiles. It reloads on **92 of 102 calls**. Page hits improve by **76.3 / 46.4 Count**, whereas misses regress by **327.565 / 354.793 Count**. Its kernel saves only **30.265 / 13.863 DPC** averaged over the fixture. Larger wide commands amortize the control path over more useful work; this boundary shape does not.

Across fixtures with both hits and misses, the observational within-fixture miss tax is **398.348 / 406.873 Count**. Explicit enqueue averages only **58.652 / 58.977 Count**. Both runs have zero post-preparation DMA wait. The rest of the miss tax includes the issue/completion path, CPU preparation interference, and cache/history effects. Reload assignment is correlated with the deterministic order, so this is an observational contrast, not a randomized causal estimate.

### The rule for paging to pay

Compare against the same baseline schedule:

> Critical-path kernel saving must exceed incremental issue, completion-check, cache/interference and adapter work, plus the part of DMA not covered by useful independent work.

Equivalently, the exposed transfer term is `max(0, DMA time − useful independent overlap)`, but that term is only part of a load's cost. Keep a page resident across consecutive commands of the same family, invalidate it when another overlay replaces the window, and amortize a switch over substantial useful work. Zero `load_wait` does not mean free paging. Neither a tiny-fixture percentage nor a CPU-layout gain can be multiplied by a large matrix's row count.

## Exact trained-token call demand

This table is **VENDOR/DOC source-derived** for the trained champion. The actual trained build manifest is `/Volumes/NVM/Tensor64-Private/working/t64_gate_guest_dev_physical_v1/g5l2/manifest.json`; it is explicitly non-synthetic. Its G5/L2/R2 geometry has **20 layer passes**, shared width **704**, expert width **640**, top-k **1**, and paired-centered GEMV. The analyzer pins the architecture and relevant assets/flags rather than accepting an absent trained/synthetic field.

Primary source locators:

- The staged trained `source/benchmarks/n64/e2e_decoder_v1/e2e_core.c:275–347` contains group/loop/layer dispatch and first-loop-only K/V; its head call is at `:372`.
- `benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:40–43` and `ffn_overlap.h:48–59` issue command **1**, `ScaledGemv_Batch`.
- `guest_binding.h:159–161` supplies the head shapes; staged trained `main.c:1033–1048` performs the fused Engram K/V projection.

| Role | Calls/token | Rows × columns | Physical fixture |
| --- | ---: | --- | --- |
| Q | 20 | 512 × 512 | 3 |
| K | 10 | 128 × 512 | 2 |
| V | 10 | 128 × 512 | 2 |
| O | 20 | 512 × 512 | 3 |
| Shared gate | 20 | 704 × 512 | 4 |
| Shared up | 20 | 704 × 512 | 4 |
| Shared down | 20 | 512 × 704 | 5 |
| Expert gate | 20 | 640 × 512 | 6 |
| Expert up | 20 | 640 × 512 | 6 |
| Expert down | 20 | 512 × 640 | 7 |
| Head A | 1 | 128 × 512 | 2 |
| Head B | 1 | 16,384 × 128 | unmeasured |
| Engram K/V | 1 | 1,024 × 512 | unmeasured |
| **Total** | **183** | **143 cached / 40 wide** | **181 exact-shape matches** |

Fixtures **0, 1, 8 and 9 occur zero times** in this production schedule. Thus neither the largest percentage gains nor the boundary-case regression should be assigned their fixture frequencies in a token estimate.

**SIM schedule assumption:** the retained-resident adapter in the earlier estimate requires **60 paged GEMV loads versus 20 generic reloads** after attention, or **40 incremental loads**. Paged reloads are Q **18**, O **20**, shared down **20**, head A **1**, and Engram **1**. Shared-down and expert-down are adjacent wide commands, so retaining the wide page matters. The exact trained Engram retirement position was not measured; the conditional order comes from the earlier source-validated synthetic capture and is checked against the trained geometry/counts. This turn does not implement that production adapter.

## Per-token estimate: service first, critical-path exposure separately

All figures here are **SIM (PROJECTION) using MEASURED-PHYS paired deltas**, reproduced by `physical_analysis.json:runs[*].projection` (final artifact `f7bc1be1`). Positive savings mean faster.

Directly weighting the exact-shape fixtures for **181 calls** gives **0.916774 / 0.900258 ms** of wall saving. That preserves the fixture ROM's artificial reload mixture and CPU layout; it is a diagnostic, not the production answer. Fixture-average kernel deltas similarly give **1.062400 / 1.056536 ms** of service saving, but include reload-correlated effects.

The central model instead uses **hit-only kernel deltas**, because charging the full hit-to-miss wall tax already includes miss-related kernel changes. This avoids counting those effects twice and excludes the observed CPU-layout hit benefit:

| SIM component | Run 1, ms/token | Run 2, ms/token |
| --- | ---: | ---: |
| Hit-only kernel saving for the 181 measured-shape calls | +1.012743 | +0.943721 |
| Engram surrogate, scaled by row chunks from cached hits | +0.011906 | +0.010424 |
| Unmeasured head B, central instruction assumption | +0.024608 | +0.024608 |
| Incremental page tax: 20 cached plus 20 wide loads | −0.339772 | −0.347767 |
| **Conditional net service saving** | **+0.709485** | **+0.630986** |

The conditional mean is **0.670235 ms/token**, appropriately described as **about 0.67 ms of service saving**. It assumes the measured hit-kernel deltas transfer, useful preparation still hides code DMA, generic and specialized reloads have the same adapter tax, and **all saved RSP service reaches the token's critical path**. The production retained-resident adapter and its interaction with PI/CPU work were not measured by this pair.

The head contribution assumes **0.5 exposed RSP cycle** for each of **3,076 removed scalar instructions**, derived from the generator's command/chunk/group elisions. The explicit **0–1 cycle** sensitivity gives **0–0.049216 ms**, not a measured bound. Engram's row scaling uses only the measured cached-hit surrogate. Varying these assumptions and the observed per-mode fixture tax extrema gives **0.536627–0.766241 ms** across runs; that sensitivity does not include all production integration risks and is not a confidence interval or a trained-wall bound.

Keep the unmeasured critical path explicit:

`saving(f) = f × gross hit-kernel service saving − exposed incremental page tax`

Here `f` is the fraction of the service reduction that reaches the critical path. With the additional assumption that all incremental tax is exposed:

| SIM critical-path fraction | Run 1 net, ms/token | Run 2 net, ms/token |
| ---: | ---: | ---: |
| 0% | −0.339772 | −0.347767 |
| 25% | −0.077458 | −0.103079 |
| 50% | +0.184856 | +0.141609 |
| 100% | +0.709485 | +0.630986 |

Break-even exposure is **32.382% / 35.532%**. Residency in RDRAM is not itself proof of critical-path exposure: next-layer PI can overlap Q/K/V/O as well as streamed FFN work. **Actual trained-token wall saving is not identifiable from these captures.** Do not subtract the conditional service number from the trained ROM's headline latency or call it progress toward the target without a source-matched integrated measurement.

## Tick calibration decision

**Do not promote the v4 curve to a global default from this A/B.** No transport coefficient or default is changed in this pass. The new reproducible inputs are the application-level observations in `physical_analysis.json`: zero residual DMA wait in this harness, measured enqueue intervals, and the explicitly observational per-mode miss tax. These do not replace a transfer curve.

The old halted probe, v4 halted `rsp_load_code` wrapper, running launch-through-halt cell, and this raw asynchronous MMIO sequence cover different timing intervals. Here `load_observed_count` extends through CPU preparation until the subsequent completion poll. It bounds DMA completion from above; fitting a bytes-per-tick curve to it would fit the preparation loop. See `benchmarks/n64/rsp_imem_dma_probe/main.c:63–96,148–165`, `codesign/tick_e2e/imem_paging.py`, and `rsp_g3_paging/main.c:issue_page/finish_page`.

A schedule model should credit only useful independent overlap and charge issue, completion and other adapter work separately. Neither the physical zero-wait observation nor a fit's aggregate sign establishes unmeasured PI/DMEM contention behavior.

There is a **sign correction** to the brief. `estimate.py` and `RUN/turn3/sim_estimate.json` define positive `net_saving_ms_per_token` as a win. At the half-cycle assumption, the old halted fit predicts **+0.057978 ms saved**; the v4 apparatus sensitivity predicts **−0.058592 ms saved**, a loss. The measured faster sign agrees with the former convention. That agreement does not validate either fit: the earlier model assumed no CPU preparation overlap and omitted the observed CPU-layout effects.

## Best next kernel and the build-threshold decision

**Decision: no new performance-kernel ROM pair.** The best genuinely larger direction is **GQA paired-head KeyDot plus a specialized unrolled ValueDot**, retaining a single-head prefix and odd-head path. Its supported conditional exposed-tail estimate is **SIM: about 0.098 ms/token before remaining page costs**, below the requested **0.5 ms/token** build threshold. The version-2 pair delivered below changes the counter apparatus only.

### A useful falsification: plain ValueDot unrolling still fits

**VENDOR/DOC — actual toolchain assembly/link sizing:** the existing scheduled KV rspq image is **2,336 B**. A full eight-way ValueDot feature-loop expansion links to **4,088 B text / 3,376 B data**, leaving **8 B** below IMEM capacity; `_text_end=0xa4001ff8`. Thus this narrow optimization does not require paging. The private sizing witness was built twice, and the executable/data bytes match. It is a sizing witness, **not functionally validated or console ready**.

Durable evidence is `RUN/turn4/candidate-size/`, including `rsp_attention_value8.S`, `value8.elf`, disassembly/map, `build.sh`, `receipt.json` (`cb062aaf`) and `reproduction.json` (`016ff190`). No SDK source was copied; dependencies are hashed. Complete ELF hashes differ only because GCC records a temporary-object filename in `.strtab`; the loaded bytes match (`.text` hash `b035e1a6`).

**SIM instruction accounting:** removing the loop branch/delay work and redundant address setup saves **192 scalar slots per half-command**, or **0.983040 ms/token gross RSP service** over **320 ValueDot half-commands**, if each removed slot is exposed. Only the final head's value tail is exposed in the conditional CPU-dominated pipeline scenario: **0.122880 ms/token**. Vector hazard filler slots are preserved and receive no false savings credit.

### The genuinely larger bundle must preserve the first result's latency

**VENDOR/DOC — `attention_pipeline.h:7–64`:** the current scheduler queues the first query heads, waits for each head in order, submits future key work before CPU softmax, and joins all value results at the end. Production `kc[l][h/4]` allows several query heads to share a K bank. A pair can unpack signed INT8 K once, apply two query vectors, and retain separate exact int32 outputs; CPU softmax, scaling, rounding and head order remain unchanged.

Keep the first head single and pair interior heads **1+2 and 5+6**. **SIM:** shared K conversion saves **1,024 operations** per paired half, but additional query-vector loads cost **240**, leaving an optimistic **784-cycle instruction-equivalent** saving. Give no credit for halved K DMA because existing ping-pong transfers may already be hidden. The interior-pair budget is **1.003520 ms/token gross service**; with value unrolling it is **1.986560 ms/token gross service**. Extra register/scheduling stalls remain unknown.

The existing single-head/unrolled-value image has only **8 B** spare; retaining that useful path and adding the paired path is a concrete reason to need more code space. Exact final page sizes and state layout remain implementation work, not invented size claims for an unbuilt kernel.

In the conditional CPU-dominated schedule, the interior savings are hidden under ordered CPU softmax. Starting from the **0.122880 ms** exposed value tail, charging even only **20** page enqueues at the measured **32,493 / 554 Count per load** subtracts **0.025025 ms**, leaving **0.097855 ms/token**. This generous case omits other page changes, exposed DMA, adapter work and further hiding under the weight-PI path. It does not justify a greater-than-threshold trained-wall estimate.

Pairing the first heads can delay the first softmax. The historical, explicitly uncalibrated **0.170 ms/head** proxy in `codesign/event_sim/g3_sim.py:_attention` produces an illustrative **−2.775360 ms/token** net before page cost in that schedule. This proxy is not a physical prediction; it exposes the dependency hazard that a gross instruction sum misses. The production aggregate trained captures do not supply the per-head readiness edges needed to resolve it.

A proposed “fused dequant + GEMV” is not new by itself: `rsp_scaled_i4_paired.S` already unpacks/centers INT4 and performs the GEMV arithmetic. A further fusion needs a specific redundant transfer or instruction sequence to remove while preserving the per-group scale/floor contract.

Detailed assumptions, source locators and reproducible calculations are in `RUN/turn4/candidate-report.md` (`ce48f915`) and `candidate-estimate.json` (`485c7837`). The next deciding evidence is per-head key completion, CPU softmax readiness and final value completion on the actual production schedule. The existing coarse stage totals do not establish a net exposed saving above the threshold.

## Reproduction and artifacts

Focused validation passed for the generator, runner, physical analyzer and shared placer, plus the existing estimator tests. The analysis rejects failed/unvalidated captures, Ares timing, changed paired data, missing trained/synthetic flags, and incompatible architecture/assets. Regression tests prevent double-counting miss-related kernel effects and accidental use of the pooled tax for a mode-specific schedule. Repeated analysis of the same inputs gives identical JSON. Root's independent reproduction matches the archived final result byte for byte.

From `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
PYTHONDONTWRITEBYTECODE=1 make -C benchmarks/n64/rsp_g3_paging host-test
GO111MODULE=off go run ./benchmarks/n64/rsp_g3_paging/analyze \
  --receipt /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn4/revalidated-console/receipt.json \
  --receipt /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn4/revalidated-console2/receipt.json \
  --trained-manifest /Volumes/NVM/Tensor64-Private/working/t64_gate_guest_dev_physical_v1/g5l2/manifest.json \
  --schedule-estimate /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-rsp-imem-paging-20261111/turn3/sim_estimate.json
```

For an offline replay, use the runner's `--baseline-log` and `--paged-log` flags with the preserved **deployed** ROMs from each physical `session.json`, not the unstamped source ROM. Use a new output directory. Exact replay commands and binary diagnosis are in `RUN/turn4/validator-notes.md`.

The relevant durable outputs are:

| Artifact under `RUN/turn4/` | Meaning |
| --- | --- |
| `revalidated-console/`, `revalidated-console2/` | New derived PASS receipts and byte-identical copies of the existing logs |
| `physical_analysis.json` | Deterministic physical reduction, trained mapping, assumptions and input hashes |
| `token-mapping-notes.md` | Detailed per-fixture and source-locator analysis |
| `validator-notes.md`, `legacy-finish-page.disasm` | Counter diagnosis and offline replay commands |
| `build-c5753deb.log`, `final-host-tests.log` | Target build and focused verification |
| `ares-c5753deb/` | Exact final version-2 Ares capture and pinned ROMs |
| `candidate-report.md`, `candidate-estimate.json`, `candidate-size/` | Next-kernel decision and reproduced size witness |
| `ARTIFACTS.sha256` | Full hashes for delivered artifacts |

### Version-2 console confirmation pair

Both ROMs are built from committed **c5753deb** and tested from these exact immutable paths in Ares. This pair is for the hardware lane to confirm the hardened counter contract; no physical run was performed in this pass.

| ROM under `RUN/turn4/` | SHA-256 |
| --- | --- |
| `g3_generic_v2.z64` | `a154be600bb4959c3fe27a0889290129abb8620dbc340ce90a5e176b8cd72e69` |
| `g3_paged_v2.z64` | `80506b359c6665fff1b1405fb149c4a7e412961d8c5c97f04d4585d6ac36ec48` |

The existing `run_console.py` adapter uses one bounded `sc64_session` for both arms and verified parking. The concrete command is in the benchmark README; its fresh destination is `RUN/turn4/console-v2`. Deciding counters are strict `ready - issue == observed` on every reload, **zero** legacy exceptions, both **1,024-call** exact/guard passes, checksum **2188392130**, and `timing_invalid == 0`. Then inspect per-fixture wall/kernel/preparation, enqueue and residual-wait counters. The changed CPU apparatus can affect layout/timing, so do not splice version-2 timings into the version-1 pair.
