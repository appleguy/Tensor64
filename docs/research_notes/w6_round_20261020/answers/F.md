# W6 answer F

### Q1

**Ranking by expected product-quality gain per ms/token at `1.0 tok/s` (`1000 ms/token` MEASURED):** `d > b > f (stage overlap) > c > a > h > g > e`.

**Top 3 to build:**
1. **(d) Lookup memories (Engram on SD):** `1.0x -> 1.5x` rows gave `-0.017` NLL (MEASURED) and `0.5x -> 1.0x` gave `-0.018` NLL (MEASURED). Scaling to `12x` (`~428 MB` MEASURED, `~805.6M` table params, DERIVED: `8 * 100.7M`) costs only `+9.8 ms/token` (DERIVED: `440.1 - 430.3 ms` MEASURED) for `8` (MEASURED) random SD reads (`~ -0.036` NLL HYPOTHESIS = `-0.0037 NLL/ms` DERIVED) and directly boosts factual recall without touching RDRAM.
2. **(b) Streamed core groups (C3):** Untying `2` groups of `3` blocks adds `+6.69M` unique dense params (MEASURED; `+42%` more than `L257`'s `+4.72M` FFN-only gain, DERIVED: `(6.69 - 4.72) / 4.72`) across both attention and FFN and breaks the `4`-loop (MEASURED) weight-tying bottleneck (`-0.075` NLL HYPOTHESIS) for `+62.1 ms/token` in RING (DERIVED: `492.4 - 430.3 ms` MEASURED), or `+25.0 ms/token` (HYPOTHESIS) by keeping `1` group (`3.40 MB`, DERIVED: `6.79 / 2`) resident and streaming `1` group (`230 ms` PI floor, DERIVED: `3.40 / 14.76`).
3. **(f) CPU+RSP concurrent stage execution (excluding CPU GEMV):** Overlapping CPU `softmax` (`50.3 ms` MEASURED) and `SwiGLU` + epilogues (`~47.7 ms` DERIVED: `39.0 + 8.7 ms`) behind RSP dots/GEMVs saves `49.5–78.0 ms/token` (DERIVED/HYPOTHESIS) at `0` quality loss, buying latency for `(b)` and `(d)`.

**Drop:**
- **(c) Streamed MoE (C2):** Previous-token routing costs `+0.012` NLL (MEASURED), `4`-loop expert reuse blunts depth specialization, and token-level routing duplicates Engram.
- **(a) Wider/deeper resident dense:** `L257` (`FFN 2048` MEASURED) hurt `MC600 acc_norm` by `-0.030` (MEASURED) and overflowed RDRAM (`9.0–9.3 MB` SIM vs `7.60 MB` MEASURED); `FFN 1344` costs `+65.1 ms/token` (DERIVED: `495.4 - 430.3 ms` MEASURED) for `-0.025` NLL (DERIVED), and `6` loops (`C5`) adds `0` params (MEASURED) at `+50%` body latency (`~+197 ms` DERIVED: `0.5 * 393.7 ms`).
- **(h) Speculative decoding:** Despite `batch-k` (`+160 MMAC/s` per column MEASURED), CPU stages (`168.8 ms/token` MEASURED) scale linearly per verified token while high base perplexity (`22.0`, DERIVED: $\exp(3.0917)$ from `3.0917` MEASURED) keeps draft acceptance too low (`~18%` HYPOTHESIS) to amortize wasted CPU work.
- **(g) RSP kernel redesign:** Only `0.084` of `0.518 RSP cycles/MAC` (`16.2%`, DERIVED: `0.084 / 0.518` from MEASURED) is unattributed, and moving `softmax`/`RMSNorm`/`SwiGLU` to RSP was `1.8x–2.0x` slower (MEASURED).
- **(e) INT2/ternary weights:** RSP INT2 unpack is slower than INT4 (MEASURED) and degrades small-core accuracy while `64 MiB` SDRAM + `512 MB` SD (MEASURED) already remove capacity limits.

---

### Q2

| Candidate (vs `L255`: `3.0917` Val NLL MEASURED, `0.308` MC600 `acc_norm` MEASURED, at `2.8B` tokens MEASURED) | Val NLL $\Delta$ Point | Val NLL $\Delta$ 80% Interval | MC600 `acc_norm` $\Delta$ Point | MC600 `acc_norm` $\Delta$ 80% Interval | First Proxy Budget Matching `2.8B` Ranking |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **C1a:** Engram `4x` rows (`142.6 MB` MEASURED, `268.5M` table params DERIVED: `100.7M * 4 / 1.5`) | `-0.024` (HYPOTHESIS) | `[-0.032, -0.016]` (HYPOTHESIS) | `+0.010` (HYPOTHESIS) | `[+0.000, +0.020]` (HYPOTHESIS) | `650M` tokens (HYPOTHESIS) |
| **C1b:** Engram `12x` rows (`~428 MB` MEASURED, `805.6M` table params DERIVED: `100.7M * 12 / 1.5`) | `-0.036` (HYPOTHESIS) | `[-0.048, -0.024]` (HYPOTHESIS) | `+0.016` (HYPOTHESIS) | `[+0.004, +0.028]` (HYPOTHESIS) | `650M` tokens (HYPOTHESIS) |
| **C2a:** MoE top-`1` of `8` x `512` + shared `512` (`+16.5M` FFN params DERIVED: `3 * 3 * 512 * 3584`) | `-0.028` (HYPOTHESIS) | `[-0.042, -0.014]` (HYPOTHESIS) | `+0.005` (HYPOTHESIS) | `[-0.010, +0.020]` (HYPOTHESIS) | `650M` tokens (HYPOTHESIS) |
| **C2b:** MoE top-`1` of `32` x `512` + shared `512` (`+73.1M` FFN params DERIVED: `3 * 3 * 512 * 15872`) | `-0.042` (HYPOTHESIS) | `[-0.060, -0.024]` (HYPOTHESIS) | `+0.010` (HYPOTHESIS) | `[-0.006, +0.026]` (HYPOTHESIS) | `650M` tokens (HYPOTHESIS) |
| **C3:** Streamed ping-pong cores (`2` groups x `3` blocks x `2` loops, `+6.69M` dense params MEASURED) | `-0.075` (HYPOTHESIS) | `[-0.095, -0.055]` (HYPOTHESIS) | `+0.018` (HYPOTHESIS) | `[+0.002, +0.034]` (HYPOTHESIS) | `650M` tokens (HYPOTHESIS) |
| **C4:** Resident `FFN 1344` (`+1.47M` dense params DERIVED: `3 * 3 * 512 * 320`; `37%` of `L257` `-0.068` MEASURED) | `-0.025` (DERIVED) | `[-0.033, -0.017]` (HYPOTHESIS) | `-0.006` (HYPOTHESIS) | `[-0.020, +0.008]` (HYPOTHESIS) | `650M` tokens (HYPOTHESIS) |
| **C5:** `L258` (`6` loops = `18` passes, `+50%` compute MEASURED, `0` new params MEASURED) | `-0.015` (HYPOTHESIS) | `[-0.025, -0.005]` (HYPOTHESIS) | `+0.004` (HYPOTHESIS) | `[-0.008, +0.016]` (HYPOTHESIS) | `650M` tokens (HYPOTHESIS) |

---

### Q3

**Yes—for non-GEMV elementwise/reduction stages that fit in the `8 KiB` (MEASURED) D-cache, but NOT for CPU scalar INT4 GEMV (`3.6 MMAC/s` MEASURED vs RSP `120.7 MMAC/s` MEASURED).** During RSP INT4 GEMV (`120.7 MMAC/s` MEASURED), SP DMA weight loads consume only `8.3%` of RSP cycles (DERIVED: `0.043 / 0.518` from MEASURED) and `60.35 MB/s` of RDRAM bandwidth (DERIVED: `120.7 MMAC/s * 0.5 B/MAC`), leaving RDRAM free `~80.8%` of wall time (DERIVED: `1 - 60.35 / 315.5` from `304–327 MB/s` MEASURED).

**Single-Pass Overlapped Schedule (`12` passes/token MEASURED):**
1. **Q/K/V + RoPE + Query Quant (`29.3 ms` RSP DERIVED: `3.54M / 25.56M * 211.8 ms`; `16.4 ms` CPU epilogue/RoPE/quant/KV-store DERIVED):** Issue Q (`8` heads) and K/V (`2` heads, loop `1` only) in `4` head-pair chunks (`128` rows = `64 KiB` weights). While RSP computes chunk `c+1` and starts `K_0` key dot (`0.139 ms/head` DERIVED: `13.3 ms / 96`), CPU runs dequant epilogue + `RoPE` (`4.7 ms` MEASURED) + `query quantization` (`8.1 ms` MEASURED) + `KV store` (`0.9 ms` MEASURED) on chunk `c` (`256 B` per head in D-cache), hiding `~11.0 ms/token` (HYPOTHESIS).
2. **Attention Head Pipeline (P1, `24.2 ms` RSP dots DERIVED: `13.3 + 10.9 ms`; `50.3 ms` CPU softmax MEASURED):** For head `h = 0..7`, CPU runs `softmax + weight quant` for head `h` (`0.524 ms/head` DERIVED: `50.3 ms / 96`, `512 B` in D-cache) while RSP executes `K_{h+1}` + `V_{h-1}` (`0.252 ms/head` DERIVED: `(13.3 + 10.9) / 96`). Because `0.524 ms > 0.252 ms` (DERIVED), RSP finishes early on every interior head; only `K_0` (`1.66 ms` DERIVED: `13.3 / 8`) and `V_7` (`1.36 ms` DERIVED: `10.9 / 8`) remain exposed on RSP. As each `V_h` completes, CPU overlaps `finalize` (`2.1 ms` MEASURED) + running `max|x|` for `Out` quantization (`6.3 ms` DERIVED: `1/3 * 18.9 ms`), leaving only the final `512`-element scale-and-cast serial (`~5.5 ms` saved HYPOTHESIS).
3. **Out GEMV (`26.1 ms` RSP DERIVED) and Down GEMV (`52.1 ms` RSP DERIVED) -> Fused Epilogue + Residual + RMSNorm Stats (`21.8 ms` norm MEASURED):** Split `Out` and `Down` GEMVs into `4` chunks of `128` rows. While RSP computes chunk `c+1`, CPU runs `epilogue + residual add + running sum(x^2) and max|x|` for chunk `c`. After `c=3`, CPU runs only the final `512`-element rsqrt/scale/quant pass (`~0.35 ms/norm` HYPOTHESIS), hiding `~16.0 ms/token` (HYPOTHESIS).
4. **FFN Gate+Up Pipeline (P2, `104.3 ms` RSP DERIVED: `12.58M / 25.56M * 211.8 ms`):** Split `Gate` and `Up` into `4` chunks of `256` rows (`2.17 ms/chunk/pass` RSP DERIVED: `104.3 / 48`). While RSP computes chunk `k+1`, CPU runs `Gate/Up epilogues` (`~8.7 ms` DERIVED) + `SwiGLU` (`~39.0 ms` DERIVED from `43.1 ms` MEASURED) + running `max|x|` for `Down` quant on chunk `k` (`3 KiB` working set in `8 KiB` D-cache; `0.99 ms/chunk/pass` DERIVED). Chunks `k=0..2` (`3/4` of CPU work = `35.8 ms` DERIVED) hide completely behind RSP; after `k=3`, CPU runs `k=3` (`11.9 ms` DERIVED) + final `1024`-element scale-pack (`~4.0 ms` HYPOTHESIS).

**Limits on Overlap:**
- **Global scale barriers:** Single-scale per-vector quantization before `Q`, `Out`, and `Down` GEMVs and `RMSNorm` (`sum(x^2)`) forbid launching the next GEMV until row `N-1` finishes.
- **Stage imbalance:** In attention, CPU `softmax` (`50.3 ms` MEASURED) exceeds RSP `K+V` dots (`24.2 ms` DERIVED) by `26.1 ms` (DERIVED); in `Out`/`Down`/`Head` GEMVs (`112.6 ms` RSP DERIVED: `26.1 + 52.1 + 34.4 ms`), RSP exceeds available CPU work.
- **Command & cache overhead:** `~280` extra RSP commands/token cost `~5.6 ms` (DERIVED: `280 * 0.020 ms` MEASURED); CPU must `HitInvalidate` only RSP DMA output ranges (`~1.5 ms/token` HYPOTHESIS) and keep chunk working sets `<= 4 KiB` to avoid thrashing the `8 KiB` (MEASURED) direct-mapped D-cache; SP DMA serializes CPU RDRAM misses (`<=5%` overlap MEASURED), adding `~19%` (DERIVED) to uncached/miss portions.

**Bounds for CTRL (`439.8 ms` SOL5 MEASURED / `435.0 ms` median DERIVED):**
- **Theoretical Lower Bound:** **`299.5 ms/token`** on SOL5 (DERIVED: `270.4 ms` RSP total + `26.1 ms` attention CPU excess + `3.0 ms` `K_0/V_7` edges; **`294.7 ms/token`** DERIVED on `435.0 ms` CTRL).
- **Expected CTRL with Schedule:** **`361.8 ms/token`** on SOL5 (DERIVED: `439.8 - 78.0 ms` net savings) or **`357.0 ms/token`** `[348.0, 368.0]` (HYPOTHESIS) on the `435.0 ms` (DERIVED) CTRL baseline.

---

### Q4

**PI Bus: YES, keep PI near `~100%` utilization whenever capacity is streamed from SC64 SDRAM—with three exceptions.**
- **Why Yes:** PI DMA (`14.76 MB/s` MEASURED) is nearly orthogonal to compute: during a `4 MB` PI transfer, RSP GEMV runs at `x1.00` (MEASURED), SP DMA slows by only `x1.04–1.06` (MEASURED), and CPU scalar GEMV slows by `+0.27%` (MEASURED). Continuous PI streaming delivers up to `6.79 MB` in `460 ms` (ANALYTIC/MEASURED) (`~13.6M` INT4 params/token DERIVED) for almost zero compute slowdown.
- **When Wrong for PI:**
  1. **Active SD-card lookups (Engram C1):** SD reads and PI DMAs **serialize (times add)** (MEASURED); `8` SD reads (`9.8 ms/token` DERIVED) directly stall PI transfers.
  2. **Over-streaming beyond compute:** Streaming more bytes than `(compute_ms - SD_ms) * 14.76 KB/ms` (DERIVED) exposes hard PI wait on the critical path (`51.6 ms` in `RING` MEASURED) and incurs `5.34 ms/MB/pass` (MEASURED) if CPU reads streamed ranges.
  3. **Dense streaming when sparse lookup suffices:** `8` SD reads fetch `4 KiB/token` (DERIVED: `8 * 512 B`) from a `428 MB` (MEASURED) table in `9.8 ms` (DERIVED), beating `6.79 MB/token` (MEASURED) PI streaming on quality/ms.

**RDRAM Bus: NO—keeping RDRAM ~always busy is the WRONG design principle.**
- **Why Wrong:** All agents share one RDRAM bus (`4 x 2 MiB` dies, `2 KiB` pages, `+79–89 ns` page-miss penalty MEASURED), and CPU RDRAM streams **serialize** with SP DMA (`<= 5%` overlap MEASURED). RSP INT4 GEMV achieves `120.7 MMAC/s` (MEASURED) precisely because it computes inside `4 KiB` DMEM (`0.518 cycles/MAC` MEASURED) while SP DMA loads take only `8.3%` of cycles (DERIVED: `0.043 / 0.518`) and `~19.2%` of peak SP DMA bandwidth (DERIVED: `60.35 / 315.5 MB/s`). Keeping RDRAM `~80%` free of SP DMA is what permits zero-stall PI prefetches (`x1.00` MEASURED) and fast CPU cache fills (`37.5 MB/s` MEASURED).
- **Only exception:** Pure PI-floor-bound phases with CPU halted and RSP idle. Otherwise, the right RDRAM principle is **maximize reuse inside `4 KiB` DMEM and `8 KiB` D-cache and minimize RDRAM bus occupancy**.

---

### Q5

| Probe / Condition | Predicted Median | 80% Interval | Basis & One-Line Derivation |
| :--- | :---: | :---: | :--- |
| **CTRL** (baseline decoder, `ms/token`) | `435.0 ms` (DERIVED) | `[430.0, 443.0]` (HYPOTHESIS) | DERIVED: midpoint of `430.3, 430.4, 439.8, 442.4 ms` (MEASURED). |
| **P1:** Attention head pipelining (`ms/token`) | `417.0 ms` (DERIVED) | `[411.0, 425.0]` (HYPOTHESIS) | DERIVED: `435.0 - 21.2 ms` (`7/8` of `13.3+10.9 ms` MEASURED dots hidden under `50.3 ms` MEASURED softmax) `+ 3.2 ms` (`168 * 20 us` MEASURED cmd + contention) = `-18.0 ms` vs CTRL. |
| **P2:** FFN `4`-chunk pipelining (`ms/token`) | `403.5 ms` (DERIVED) | `[397.0, 411.0]` (HYPOTHESIS) | DERIVED: `435.0 - 35.8 ms` (`3/4` of `~47.7 ms` Gate/Up epilogue + SwiGLU hidden under `3/4` of `104.3 ms` Gate/Up RSP GEMV) `+ 4.3 ms` (`72` cmds + contention) = `-31.5 ms` vs CTRL. |
| **P3:** CPU `1/32` body GEMV share (`ms/token`) | `480.0 ms` (DERIVED) | `[465.0, 498.0]` (HYPOTHESIS) | DERIVED: RSP `31/32 * 211.8 = 205.2 ms`, but CPU `1/32 * 25.6M = 0.80M` MACs at `3.6 MMAC/s` (MEASURED) takes `222.2 ms` solo and `~257 ms` with `~19%` SP-DMA serialization = `+45.0 ms` slower than CTRL. |
| **P5:** Interrupt-chained `RING` (`ms/token`) | `468.0 ms` (DERIVED) | `[462.0, 476.0]` (HYPOTHESIS) | DERIVED: `460.0 ms` PI floor (ANALYTIC) `* 1.003` contention (MEASURED) `+ 6.6 ms` ISR/slot-handoff tail (vs `492.4 ms` MEASURED RING, saving `24.4 ms` of `51.6 ms` MEASURED wait). |
| **P6:** `P1 + P2` together (`ms/token`) | `385.5 ms` (DERIVED) | `[378.0, 394.0]` (HYPOTHESIS) | DERIVED: Disjoint sequential blocks in each pass -> additive savings `435.0 - 18.0 - 31.5 = 385.5 ms` (`-49.5 ms` vs CTRL). |
| **P4:** `R with Cm` (`%` of `R` alone) | `98.5%` (HYPOTHESIS) | `[96.5%, 99.8%]` (HYPOTHESIS) | DERIVED: SP DMA loads are `8.3%` of `R` cycles (`0.043 / 0.518` MEASURED) and take priority over CPU; `Cm` page misses add `~15–18%` to loads only (`0.083 * 18% = 1.5%`). |
| **P4:** `R with P` (`%` of `R` alone) | `100.0%` (MEASURED) | `[99.2%, 100.2%]` (HYPOTHESIS) | MEASURED: "RSP GEMV during a 4 MB PI transfer: x1.00" (`0.083 * 5%` SP slowdown `< 0.4%` DERIVED). |
| **P4:** `R with Cm+P` (`%` of `R` alone) | `98.0%` (HYPOTHESIS) | `[95.5%, 99.5%]` (HYPOTHESIS) | DERIVED: `98.5%` (`R with Cm`) `* 99.6%` (`SP x1.05` from `P` weighted by `8.3%` load cycles) = `98.0%`. |
| **P4:** `Cm with R` (`%` of `Cm` alone) | `81.0%` (DERIVED) | `[75.0%, 87.0%]` (HYPOTHESIS) | DERIVED: `R` at `129.4 MMAC/s` (MEASURED) reads `64.7 MB/s`, occupying SP DMA (`315.5 MB/s` midpoint MEASURED) for `64.7 / 315.5 = 20.5%` of wall time while CPU stream serializes (`<=5%` overlap MEASURED). |
| **P4:** `Cm with R+P` (`%` of `Cm` alone) | `77.5%` (DERIVED) | `[71.0%, 84.0%]` (HYPOTHESIS) | DERIVED: `81.0%` (`Cm with R`) `* 96.5%` (`+3.3–3.8%` CPU cold stream slowdown during PI MEASURED) `- 0.7%` 3-way page conflict = `77.5%`. |
| **P4:** `P with R+Cm` (`%` of `P` alone) | `99.0%` (HYPOTHESIS) | `[97.5%, 99.8%]` (HYPOTHESIS) | DERIVED: `P` with SP DMA is `x1.003` (`99.7%` MEASURED); adding `Cm` RDRAM page misses adds `~0.7%` arbiter delay (`99.0%`). |

---

### Q6

**Winner from CPU+RSP overlap:** **Resident `FFN 1408 + Engram 6x on SD` (`534.7 ms` SIM) and `MoE 32x512 + shared 512 + Engram 6x on SD` (`482.7 ms` SIM)** gain the most (`~75–85 ms/token` HYPOTHESIS), whereas fully streamed `RING` (`492.4 ms` MEASURED) is pinned against its `460.0 ms` (ANALYTIC) PI-only floor and can gain at most `~24–32 ms/token` (DERIVED: `492.4 - 460.0 ms`). `FFN 1408 + Engram 6x` has zero PI wait and `1.375x` wider FFN (DERIVED: `1408 / 1024`), enlarging the `P2` SwiGLU/epilogue overlap to `~49 ms` (DERIVED: `35.8 * 1.375`) and dropping total latency from `534.7 ms` (SIM) to `~450 ms/token` (HYPOTHESIS).

**What to spend the saved `~75–85 ms/token` on:**
Do **not** spend it on wider resident FFN (`L257` hurt `MC600 acc_norm` by `-0.030` MEASURED) or extra weight-tied loops (`C5` adds `0` params MEASURED). Spend it on **streaming a second distinct `3`-block core group (`3.40 MB` DERIVED: `3 * 1.13 MB` MEASURED) over PI while keeping the first `3`-block group RDRAM-resident, paired with `12x` Engram on SD (`8` reads = `9.8 ms` DERIVED)**. Streaming `3.40 MB` takes `230.4 ms` on PI (DERIVED: `3.40 MB / 14.76 MB/s` MEASURED), which hides `100%` inside the `~357 ms` (HYPOTHESIS) overlapped compute after `8` SD reads (`9.8 ms` DERIVED), capturing **both** `C3`'s `2x` unique core parameters (`-0.075` NLL HYPOTHESIS) and `C1b`'s `12x` Engram (`-0.036` NLL HYPOTHESIS) at `~370–390 ms/token` (HYPOTHESIS).

---

### Q7

**Probe P7 — Full-Pass Reduction & Norm Pipelining on CTRL (`P6` + chunked `Out`/`Down` GEMVs + running scale reductions):**
In `P6` (`385.5 ms` DERIVED), `119.3 ms/token` of CPU work remains serial (DERIVED: `168.8 - 49.5 ms`), dominated by `RMSNorm + quant` (`21.8 ms` MEASURED), `Out/Down pre-GEMV quant` (`18.9 ms` MEASURED), remaining `GEMV epilogues + residuals` (`~12.5 ms` DERIVED), and `RoPE + query quant` (`12.8 ms` DERIVED: `4.7 + 8.1 ms`). `P7` modifies `P6` to:
1. Accumulate `max|x|` inside `P2`'s chunked `SwiGLU` loop so only the final `1024`-element scale-multiply (`~4 ms` HYPOTHESIS vs `12.6 ms` DERIVED) runs after chunk `3`.
2. Split `Out` and `Down` GEMVs into `4` chunks of `128` rows and fuse `epilogue + residual add + RMSNorm running sum(x^2) and max|x|` on chunk `c` while RSP computes chunk `c+1`.

**Number it settles:** How many `ms/token` of the remaining `66.0 ms` (DERIVED: `21.8 + 18.9 + 12.5 + 12.8 ms`) of global-scale-blocked CPU work can be hidden behind RSP GEMVs (`~28.5 ms` predicted HYPOTHESIS, settling whether CTRL reaches `~357 ms/token` HYPOTHESIS).

Needs you: nothing
