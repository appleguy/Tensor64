# Principal Recommendation: Engram Capacity Scaling & N64 Storage Co-Design (v1)

**Date:** 2026-10-16  
**Author:** Argon (Principal Architecture & Co-Design Review)  
**Scope:** Evidence review of `L110` / `L150` / `L160` vs matched controls (`L80`, `L30`, `L220`, `L200`, `L210b`), physical/simulated N64 cost model across SC64 Cartridge SDRAM and MicroSD, and Engram v3 sweep specification ([`experiments/t64_quality/engram_v3_sweep_jobs_v1.json`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/engram_v3_sweep_jobs_v1.json)).

---

## 1. Executive Decision (Lead Recommendation)

1. **Primary Deployment Tier — Quantize Engram v2/v3 tables from INT8 (`66 B/row`) to INT4 (`34 B/row`, symmetric per-row + FP16 scale) and keep the primary table 100% resident in SC64 64 MiB Cartridge SDRAM (`35.65 MB` / `34.00 MiB` at `1.0x` rows; up to `54.53 MB` / `52.00 MiB` max at `1.53x` rows):**
   - Uncompacted `1.0x` INT8 tables (`69.21 MB` / `66.00 MiB` `ANALYTIC`) overflow the physical `64.00 MiB` (`67,108,864 B` `MEASURED-PHYS`) SC64 Cartridge SDRAM once the `12.58 MB` (`12.00 MiB` `MEASURED-PHYS`) code + resident core + head weights are staged (`54.53 MB` / `52.00 MiB` `ANALYTIC` max table budget).
   - Switching `table_bits: 8 -> 4` (`34 B/row` `ANALYTIC`, already implemented with STE fake-quant in [`experiments/t64_quality/engram_v2.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/engram_v2.py)) shrinks the `1.0x` (`1,048,632`-row) table to **`35.65 MB` (`34.00 MiB` `ANALYTIC`)**, fitting entirely inside Cartridge SDRAM with **`18.87 MB` (`18.00 MiB`) of spare SDRAM headroom** (or expanding to **`1.529x` = `1,603,704` rows in `54.53 MB` / `52.00 MiB` `ANALYTIC`**) while running at **`2.13 tok/s` (`468.70 ms/tok` `SIMULATED` full tied head) to `2.31 tok/s` (`433.41 ms/tok` `MEASURED-PHYS` factorized `r128` head)** with zero MicroSD runtime seeks.
2. **Do Not Scale Table Rows $4\times$ (`L160`) at 1B Tokens; Scale Factual Exposure (`3.5B` tokens + `knowledge_v1`) and N-gram Order (`orders=[2, 3, 4]`):**
   - **`x4 > x1` (`L160` vs `L110` / `L150`) is NOT statistically significant on factual accuracy** ($\Delta\text{MC600}_{\text{chat, norm}} = -0.0050 \pm 0.0255$, $z = -0.20$ vs `L110`; $-0.0133 \pm 0.0256$, $z = -0.52$ vs `L150` `MEASURED`). Adding `+207.62 MB` INT8 (`+106.96 MB` INT4) in `L160` bought only `-0.0259` general / `-0.0407` reasoning val NLL over `L110` while slightly degrading factual MC accuracy (`-0.0024%/MB ± 0.0123%/MB` INT8) because 1.0B tokens across 4.19M rows starves Zipf-tail factual n-grams of gradient updates and inflates mean gate open probability (`0.5972` vs `0.4749` `MEASURED`).
   - Conversely, holding the `1.0x` table size fixed and training for **3.0B–5.0B tokens** (`L200` / `L210b`) produces a **statistically significant factual breakout** over `L30` ($\Delta\text{MC600}_{\text{chat, norm}} = +0.0450 \pm 0.0261$, $z = +1.73$; $\Delta\text{MC600}_{\text{chat, sum}} = +0.0733 \pm 0.0275$, $z = +2.67$, $p = 0.0076$; free-form `ref_beats_borrowed` $0.6400$ vs $0.5767$, $\text{gold\_nll} = 6.0651$ vs $6.8683$ `MEASURED`), with `knowledge_v1` (`L210b`) lifting **History MC to `0.380`** (`+8.0 pp`) and **Science MC to `0.340`** (`+7.0 pp`).
3. **Largest Table Keeping `1.5 tok/s` (`666.67 ms/tok`) and `1.0 tok/s` (`1000.0 ms/tok`) on N64:**
   - **Cartridge SDRAM only (no SD reads):** Capped by physical `64 MiB` SDRAM at **`54.53 MB` (`52.00 MiB` `ANALYTIC`)** = **`826,150` rows INT8 (`0.788x`)** or **`1,603,704` rows INT4 (`1.529x`)**, sustaining **`2.13–2.31 tok/s`** (`468.7 ms/tok` `SIMULATED` / `433.41 ms/tok` `MEASURED-PHYS`).
   - **MicroSD vertical scaling (increasing rows $M$ at fixed $H=8$ lookups/token):** Because SDHC LBA sector seek time (`0.797 ms/sector` isolated `MEASURED-PHYS`; `5.260 ms/sector` PI-contended `MEASURED-PHYS`) is $O(1)$ in table capacity, $H=8$ direct SD reads per token run at **`475.08 ms/tok` (`2.10 tok/s` `SIMULATED` from `MEASURED-PHYS` isolated SD)** or **`510.78 ms/tok` (`1.96 tok/s` `SIMULATED` from `MEASURED-PHYS` contended SD)** for **any table size up to the `4.00 GiB` (`4,294.97 MB` `ANALYTIC`) FAT32 contiguous file limit** (`~65.0M` INT8 rows / `~126.3M` INT4 rows).
   - **MicroSD horizontal scaling (increasing lookups $H$ at fixed `1x` rows/head):** When $d_{\text{mem}} = 64 H$ scales RDRAM $W_K, W_V$, the **`7.60 MB` (`7,597,480 B` `MEASURED-PHYS`) RDRAM ceiling** caps $H \le 32$ (`d_mem = 2048`), giving **`276.84 MB` INT8 / `142.61 MB` INT4 (`ANALYTIC`)** at **`514.8 ms/tok` (`1.94 tok/s` isolated SD `SIMULATED`)** and **`661.3 ms/tok` (`1.51 tok/s` contended SD `SIMULATED`)**. If $d_{\text{mem}}=512$ is held fixed in RDRAM, **contended SD (`5.260 ms/sector`)** caps **`1.5 tok/s` at $H=37$ lookups (`320.09 MB` INT8 / `164.90 MB` INT4)** and **`1.0 tok/s` at $H=101$ lookups (`873.77 MB` INT8 / `450.12 MB` INT4)**; **isolated SD (`0.797 ms/sector`)** caps **`1.5 tok/s` at $H=248$ (`2,145.5 MB` INT8 / `1,105.3 MB` INT4)** and **`1.0 tok/s` at $H=666$ (`5,761.7 MB` INT8 / `2,968.2 MB` INT4)**.

---

## 2. Evidence Review: `L110`, `L150`, `L160` vs Matched Controls (`MEASURED`)

All quality metrics below are `MEASURED` on WRX80 (`eval_factual_likelihood_v1.py`, `eval_ifeval_lite_v1.py`, and `train_t64cs.py` validation logs). Table byte sizes are `ANALYTIC` from [`experiments/t64_quality/engram_v2.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/engram_v2.py) (`1x`: `rows=[98317, 163841]`, `1,048,632` total rows = `69.21 MB` INT8 / `35.65 MB` INT4; `4x`: `rows=[393241, 655373]`, `4,194,456` total rows = `276.83 MB` INT8 / `142.61 MB` INT4).

| Run ID | Head / Engram / Data (`Tokens`) | Table MB (`INT8` / `INT4`) | Val NLL (`Gen` / `Reas`) | MC600 Chat `acc_norm` (`±SE`) | MC600 Chat `acc_sum` (`±SE`) | MC600 Plain `acc_norm` (`±SE`) | FF100 Chat `beats_3` / `gold_nll` | IFEval-120 `inst_strict` / `loose` (`p_strict`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`L80`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_english_facts_long_wrx80_v2.py) | `r128` / None / `v2` (`1.0B`) | `0.00 / 0.00` | `3.5183 / 3.1838` | `0.2600 ± 0.0179` | `0.3167 ± 0.0190` | `0.2650 ± 0.0180` | `0.5567 / 6.7615` | — |
| [`L110`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_english_facts_long_wrx80_v2.py) | `r128` / `1x v2` / `v2` (`1.0B`) | `69.21 / 35.65` | `3.3052 / 3.0310` | `0.2683 ± 0.0181` | `0.3250 ± 0.0191` | `0.2683 ± 0.0181` | `0.5667 / 7.0794` | — |
| [`L160`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_english_facts_long_wrx80_v2.py) | `r128` / **`4x v2`** / `v2` (`1.0B`) | `276.83 / 142.61` | `3.2793 / 2.9903` | `0.2633 ± 0.0180` | `0.3067 ± 0.0188` | `0.2500 ± 0.0177` | `0.5767 / 6.7763` | — |
| [`L30`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_english_facts_long_wrx80_v2.py) | `Tied` / None / `v2` (`1.0B`) | `0.00 / 0.00` | `3.4173 / 3.1085` | `0.2633 ± 0.0180` | `0.3167 ± 0.0190` | `0.2700 ± 0.0181` | `0.5767 / 6.8683` | — |
| [`L150`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_english_facts_long_wrx80_v2.py) | `Tied` / `1x v2` / `v2` (`1.0B`) | `69.21 / 35.65` | `3.1891 / 2.9266` | `0.2767 ± 0.0183` | `0.3517 ± 0.0195` | `0.2833 ± 0.0184` | `0.5933 / 6.5719` | `0.1807 / 0.2017 (0.0417)` |
| [`L220`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_long_v2_append_wave13_L220_refined_v3_1b.json) | `Tied` / `1x v2` / **`refined_v3`** (`1.0B`) | `69.21 / 35.65` | `3.1962 / —` | `0.2833 ± 0.0184` | `0.3683 ± 0.0197` | `0.2483 ± 0.0176` | `0.5700 / 6.8485` | `0.1723 / 0.1975 (0.0583)` |
| [`L200_s22890`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_long_v2_append_wave8_L200_lead_5b.json) | `Tied` / `1x v2` / `v2` (**`3.0B`**) | `69.21 / 35.65` | `3.1258 / 2.8781` | **`0.3150 ± 0.0190`** | `0.3900 ± 0.0199` | `0.2933 ± 0.0186` | `0.6367 / 6.2165` | — |
| [`L200`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_long_v2_append_wave8_L200_lead_5b.json) | `Tied` / `1x v2` / `v2` (**`5.0B`**) | `69.21 / 35.65` | **`3.1068 / 2.8606`** | `0.3083 ± 0.0189` | **`0.3900 ± 0.0199`** | **`0.3050 ± 0.0188`** | **`0.6400 / 6.0651`** | `0.1807 / 0.2185 (0.0667)` |
| [`L210b`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_long_v2_append_wave10_L210b_knowledge.json) | `Tied` / `1x v2` / `v2+kv1` (**`5.0B`**) | `69.21 / 35.65` | `3.1193 / 2.8736` (`facts: 0.6932`) | `0.3017 ± 0.0187` (`s30520: 0.3050`) | `0.3750 ± 0.0198` (`s30520: 0.3883`) | `0.2933 ± 0.0186` (`s30520: 0.3033`) | `0.6100 / 6.0702` (`s30520: 5.9872`) | `0.1597 / 0.2059 (0.0333)` |
| `L90e` / `L93e` | SFT (`v5` / `s1full`) on `L220` | `69.21 / 35.65` | — | `0.2717` / `0.2883` | `0.3533` / `0.3500` | `0.2717` / `0.2517` | `0.5967` / `0.5867` | **`0.2479`** / **`0.2311`** (`0.0583`) |

### Pairwise Factual Gain per MB of Table (`MEASURED` accuracy $\div$ `ANALYTIC` table MB)

1. **`L110` (`1x` Engram, `r128`) vs `L80` (no Engram, `r128`) at 1.0B tokens (`+69.21 MB` INT8 / `+35.65 MB` INT4):**
   - **Val NLL:** `-0.2131` general / `-0.1528` reasoning (`-0.00308 nats/MB` INT8).
   - **MC600 `acc_norm`:** Chat `+0.0083 ± 0.0255` ($z = +0.33$, **not significant**), or **`+0.0120%/MB ± 0.0368%/MB` INT8** (`+0.0234%/MB ± 0.0714%/MB` INT4). Plain `+0.0033 ± 0.0255` ($z = +0.13$).
2. **`L150` (`1x` Engram, full tied head) vs `L30` (no Engram, full tied head) at 1.0B tokens (`+69.21 MB` INT8 / `+35.65 MB` INT4):**
   - **Val NLL:** `-0.2282` general / `-0.1819` reasoning (`-0.00330 nats/MB` INT8).
   - **MC600 `acc_norm`:** Chat `+0.0133 ± 0.0256` ($z = +0.52$, **not significant** at 1B tokens), or **`+0.0193%/MB ± 0.0370%/MB` INT8** (`+0.0374%/MB ± 0.0719%/MB` INT4). Chat `acc_sum`: `+0.0350 ± 0.0272` ($z = +1.29$, `+0.0506%/MB ± 0.0393%/MB` INT8). Free-form chat `gold_nll`: `-0.2965 nats/tok` (`6.5719` vs `6.8683`).
   - **Policy-clean `L220` (`refined_v3` `1x` Engram) vs `L30`:** Chat `acc_norm` `+0.0200 ± 0.0257` ($z = +0.78$, **`+0.0289%/MB ± 0.0372%/MB` INT8**); Chat `acc_sum` `+0.0517 ± 0.0274` ($z = +1.89$, **`+0.0747%/MB ± 0.0395%/MB` INT8**).
3. **`L160` (`4x` Engram, `276.83 MB` INT8) vs `L110` (`1x` Engram, `69.21 MB` INT8) — `x4 > x1` Test (`+207.62 MB` INT8 / `+106.96 MB` INT4):**
   - **Explicit Statistical Verdict:** **`x4 > x1` (`L160` vs `L110` and `L150`) is NOT statistically significant on any factual metric, and is slightly negative on MC600.**
   - **MC600 `acc_norm` (`L160` vs `L110`):** Chat `-0.0050 ± 0.0255` ($z = -0.20$), or **`-0.0024%/MB ± 0.0123%/MB` INT8** (`-0.0047%/MB ± 0.0238%/MB` INT4); Plain `-0.0183 ± 0.0253` ($z = -0.72$, `-0.0088%/MB ± 0.0122%/MB` INT8). Against `L150`, `L160` is `-0.0133 ± 0.0256` ($z = -0.52$) chat and `-0.0333 ± 0.0255` ($z = -1.31$) plain.
   - **Why `4x` failed at 1B tokens but `1x` at 3B–5B tokens (`L200` / `L210b`) succeeded:** Over 1B tokens (`7,630` steps), expanding table rows $4\times$ reduces mean updates per row $4\times$ (`~238` vs `~954` token visits/row) without increasing how often any factual entity n-gram occurs in the training stream. Untrained/under-trained rows remain near Gaussian init while `gate_mean` drifts from `0.4749` (`L110`) to `0.5972` (`L160`, with `gate_hist0` falling from `0.2137` to `0.0515`). When the `1x` table is instead trained for `3.0B–5.0B` tokens (`L200`), `gate_mean` sharpens to `0.3975` (`gate_hist0 + hist1 = 0.4643`) and factual accuracy jumps to **`0.3083` (`0.3150` at 3.0B)** (`+0.0650%/MB ± 0.0376%/MB` INT8 / **`+0.1262%/MB ± 0.0731%/MB` INT4** on `acc_norm`, and **`+0.2057%/MB ± 0.0772%/MB` INT4** on `acc_sum`, $z = +2.67$).

---

## 3. N64 Hardware Cost Model: Cartridge SDRAM vs MicroSD

Every figure below is labeled by provenance (`MEASURED-PHYS`, `SIMULATED` via [`codesign/tools/recalibrated_simulator_v2.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/codesign/tools/recalibrated_simulator_v2.py), `ANALYTIC`, or `UNMEASURED`).

### 3.1 Measured vs Unmeasured Hardware Rates (`MEASURED-PHYS` vs `UNMEASURED`)

- **SC64 Cartridge SDRAM (`MEASURED-PHYS`):** Physical `IS42S16320F-7TL` chip is `64.00 MiB` (`67,108,864 B`, 26-bit wrap `addr & 0x03FFFFFF`). Non-Engram ROM payload (boot/kernel code + resident core + head weights) occupies `12,582,912 B` (`12.00 MiB` / `12.58 MB` `MEASURED-PHYS` in `hw_run_engram_v2`), leaving **`54,525,952 B` (`52.00 MiB` / `54.53 MB` `ANALYTIC`)** maximum Cartridge SDRAM for Engram tables. PI DMA at `PWD=5` achieves **`14.763 MB/s` (`MEASURED-PHYS`)**; fetching $H=8$ rows (`528 B` INT8) takes **`62.7 µs` p50 uncoalesced / `46.7 µs` coalesced (`MEASURED-PHYS`)** and overlaps layer-0 compute. Complete on-device Engram v2 execution (`8` hashes + PI fetch + dequant + $W_K, W_V$ RSP GEMVs + RMSNorms + gate) takes **`8.070 ms/tok` (`MEASURED-PHYS`)** (`6.300 ms/tok` `ANALYTIC` on promoted `SOL5`).
- **SC64 MicroSD Card Path (`MEASURED-PHYS` isolated/contended vs `UNMEASURED` integrated):**
  - **What IS measured (`MEASURED-PHYS`):** Direct SC64 `CMD_SD_SECTOR_SET` + `CMD_SD_READ` (512 B sector from MicroSD $\to$ FPGA buffer $\to$ PI DMA $\to$ RDRAM) is **`0.797 ms` mean / `0.792 ms` p50 / `0.850 ms` p99 (`0.642 MB/s` `MEASURED-PHYS`, `i7-sd-20261011-162710-0700`, 6,000/6,000 pass)**. Two random 512 B reads (`TOP2_ENGRAM_SIM_512B`) take **`1.598 ms` mean (`0.799 ms/read` `MEASURED-PHYS`)**. Random 4 KiB read takes **`1.517 ms` mean** (post-seek sequential slope **`4.98 MB/s` `MEASURED-PHYS`**). Under 100% continuous PI DMA contention, a 512 B random sector read degrades $6.6\times$ to **`5.260 ms` mean (`0.097 MB/s` `MEASURED-PHYS`)**.
  - **What is UNMEASURED (`UNMEASURED`):** (1) The `sc64_sd_engram.c` background SD-to-Cartridge-SDRAM staging pipeline (`~22 MB/s` / `350 µs` cited in design notes) is **unmeasured on physical N64 hardware** (verified only in host simulation `test_sd_engram_pipeline.py`; an earlier direct SD-to-SDRAM attempt without `CFG_ROM_WRITE_ENABLE` failed with FPGA error `0x4000`). (2) End-to-end transformer decoding with live per-token MicroSD sector reads is **unmeasured on physical hardware**. (3) Multi-GB FAT32 cluster-chain / FTL latency dispersion beyond the 16 MiB `i7-sd` test window is **unmeasured**.

### 3.2 Cost-Model Table Across Capacity, Quantization, and Storage Tiers

Base full-tied-head (`L150`/`L220`/`L231`) decoder without Engram is `460.673 ms/tok` (`MEASURED-PHYS` `pipeline_run1`, RDRAM `6,369,472 B` = `6.074 MiB`), `439.815 ms/tok` (`MEASURED-PHYS` `SOL5`), and `460.630 ms/tok` (`SIMULATED` `recalibrated_simulator_v2`, where the tied embedding matrix `2,162,688 B` serves as both input lookup and output head). Factorized `r128` + Engram v2 (`L110`) is `433.410 ms/tok` (`MEASURED-PHYS`, RDRAM `7,226,072 B` = `6.891 MiB` $\le 7,597,480\text{ B}$ `7.60 MB` ceiling).

| Config (`orders`, $K$, $d_h$, `bits`, mult) | Table Size (`MB` / `MiB` `ANALYTIC`) | Fetched / Tok (`Raw` / `SD 512B` `ANALYTIC`) | RDRAM Peak (`Full Tied` `ANALYTIC` from `MEAS`) | Fits Cart `52 MiB`? | Cart SDRAM `ms/tok` (`tok/s`) `SIMULATED` | Pure SD Isolated `ms/tok` (`tok/s`) `SIMULATED` | Pure SD Contended `ms/tok` (`tok/s`) `SIMULATED` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.5x INT8`** (`[2,3]`, $4\times 64$, `b8`, `0.5x`) | `34.61 / 33.00` | `528 B / 4,096 B` | `6.653 MB (6.345 MiB)` | **Yes (`63%`)** | **`468.70` (`2.13`)** | `475.08` (`2.10`) | `510.78` (`1.96`) |
| **`0.788x INT8` (Max Cart INT8)** | **`54.53 / 52.00`** | `528 B / 4,096 B` | `6.653 MB (6.345 MiB)` | **Yes (`100%`)** | **`468.70` (`2.13`)** | `475.08` (`2.10`) | `510.78` (`1.96`) |
| **`1.0x INT8`** (`L150` / `L220` / `L231`) | `69.21 / 66.00` | `528 B / 4,096 B` | `6.653 MB (6.345 MiB)` | **No (`127%`)** | *Spills (`470.1`–`479.8` hybrid)* | `475.08` (`2.10`) | `510.78` (`1.96`) |
| **`4.0x INT8`** (`L160` rows, `4.19M` rows) | `276.83 / 264.01` | `528 B / 4,096 B` | `6.653 MB (6.345 MiB)` | **No (`508%`)** | *Spills (`473.8`–`502.5` hybrid)* | `475.08` (`2.10`) | `510.78` (`1.96`) |
| **`1.0x INT4` (Recommended Primary)** | **`35.65 / 34.00`** | **`272 B / 4,096 B`** | **`6.653 MB (6.345 MiB)`** | **Yes (`65%`)** | **`468.70` (`2.13`)** | `475.08` (`2.10`) | `510.78` (`1.96`) |
| **`1.529x INT4` (Max Cart INT4)** | **`54.53 / 52.00`** | **`272 B / 4,096 B`** | **`6.653 MB (6.345 MiB)`** | **Yes (`100%`)** | **`468.70` (`2.13`)** | `475.08` (`2.10`) | `510.78` (`1.96`) |
| **`2.0x INT4`** (`2.10M` rows) | `71.31 / 68.00` | `272 B / 4,096 B` | `6.653 MB (6.345 MiB)` | **No (`131%`)** | *Spills (`470.2`–`478.6` hybrid)* | `475.08` (`2.10`) | `510.78` (`1.96`) |
| **`1.0x INT4` `orders=[2,3,4]`** ($H=12, d_{\text{mem}}=768$) | `35.66 / 34.00` | `408 B / 6,144 B` | `6.788 MB (6.474 MiB)` | **Yes (`65%`)** | **`472.18` (`2.12`)** | `481.74` (`2.08`) | `535.30` (`1.87`) |
| **`1.0x INT4` `heads=2, d_h=128`** ($H=4, d_{\text{mem}}=512$) | `34.60 / 33.00` | `264 B / 2,048 B` | `6.653 MB (6.345 MiB)` | **Yes (`63%`)** | **`468.66` (`2.13`)** | **`471.85` (`2.12`)** | **`489.70` (`2.04`)** |
| **Horizontal Max `1.5 tok/s` (`H=32, d_mem=2048`)** | `276.84` (`b8`) / `142.61` (`b4`) | `2,112 B` / `16,384 B` | **`7.463 MB (7.118 MiB)`** ($\le 7.60\text{ MB}$) | **No** | — | **`514.81` (`1.94`)** | **`661.32` (`1.51`)** |
| **Horizontal Max `1.5 tok/s` (`H=37, d_mem=512` fixed)** | `320.09` (`b8`) / `164.90` (`b4`) | `2,442 B` / `18,944 B` | `6.653 MB (6.345 MiB)` | **No** | — | `498.19` (`2.01`) | **`663.32` (`1.51`)** |
| **Horizontal Max `1.0 tok/s` (`H=101, d_mem=512` fixed)** | `873.77` (`b8`) / `450.12` (`b4`) | `6,666 B` / `51,712 B` | `6.653 MB (6.345 MiB)` | **No** | — | `549.20` (`1.82`) | **`999.96` (`1.00`)** |

---

## 4. Engram v3 Sweep Design (`experiments/t64_quality/engram_v3_sweep_jobs_v1.json`)

All 9 training jobs (`L240`–`L248`, plus 22 paired `_factual` and `_ifeval` evaluation jobs = 31 entries in [`experiments/t64_quality/engram_v3_sweep_jobs_v1.json`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/engram_v3_sweep_jobs_v1.json)) use the SHA-pinned policy-clean `refined_v3` view (`0e5034d4eb22bebba6402d86c191d6e85164ba74286132ab3826ff72c586fdac`, `reasoning`/FineMath excluded), stay strictly $\le 5.45\text{ h}$ ($\le 6.0\text{ h}$ limit) on RTX 4090, and are validated by [`experiments/t64_quality/test_engram_v2.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/test_engram_v2.py):

| Job ID | Base Match (`Steps` / `Tokens` / `Est. RTX 4090 h`) | Sweep Axis Tested | Engram v3 Spec (`orders`, `K`, `d_h`, `rows`, `bits`) | Deployed Table (`MB` / `MiB`) | Curriculum Mix on `refined_v3` |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `L240_ev3_1b_int4_1x_cartfit` | `L220` (`7,630` / `1.0B` / `1.56 h`) | **INT4 `1.0x` Cart-SDRAM fit** (`qat_start=0.50`) | `[2,3]`, `4×64`, `[98304, 163840]`, **`b4`** | `35.65 / 34.00` (Cart-fit) | `general=1.0` |
| `L241_ev3_1b_int4_1p5x_cartmax` | `L220` (`7,630` / `1.0B` / `1.58 h`) | **Max Cart-SDRAM `1.5x` INT4** | `[2,3]`, `4×64`, `[147456, 245760]`, **`b4`** | `53.48 / 51.00` (Cart-max) | `general=1.0` |
| `L242_ev3_1b_int8_0p5x_half` | `L220` (`7,630` / `1.0B` / `1.54 h`) | **Iso-byte `0.5x` INT8 vs `1.0x` INT4 (`L240`)** | `[2,3]`, `4×64`, `[49152, 81920]`, **`b8`** | `34.61 / 33.00` (Cart-fit) | `general=1.0` |
| `L243_ev3_1b_orders234_int4` | `L220` (`7,630` / `1.0B` / `1.68 h`) | **N-gram orders `[2, 3, 4]`** (`left_ctx_len=3`) | **`[2,3,4]`**, `4×64`, `[65536, 98304, 98304]`, `b4` | `35.66 / 34.00` (Cart-fit) | `general=1.0` |
| `L244_ev3_1b_heads2_dh128_int4` | `L220` (`7,630` / `1.0B` / `1.52 h`) | **Low-seek heads (`K=2, d_h=128`, $H=4$)** | `[2,3]`, **`2×128`**, `[196608, 327680]`, `b4` | `34.60 / 33.00` (Cart-fit) | `general=1.0` |
| `L245_ev3_1b_heads8_dh32_int4` | `L220` (`7,630` / `1.0B` / `1.72 h`) | **High-head collision filter (`K=8, d_h=32`, $H=16$)** | `[2,3]`, **`8×32`**, `[49152, 81920]`, `b4` | `37.75 / 36.00` (Cart-fit) | `general=1.0` |
| `L246_ev3_1b_refined_v3_knowledge_int4` | `L220` (`7,630` / `1.0B` / `1.56 h`) | **`knowledge_v1` mix at 1.0B on `refined_v3`** | `[2,3]`, `4×64`, `[98304, 163840]`, `b4` | `35.65 / 34.00` (Cart-fit) | `gen=0.78,sw=0.06,facts=0.16` |
| `L247_ev3_3p5b_refined_v3_knowledge_int4` | `L231` (`26,700` / `3.50B` / `5.30 h`) | **3.5B `refined_v3 + knowledge_v1` + INT4 `1x`** | `[2,3]`, `4×64`, `[98304, 163840]`, `b4` | `35.65 / 34.00` (Cart-fit) | `gen=0.78,sw=0.06,facts=0.16` |
| `L248_ev3_3p5b_refined_v3_o234_2x_knowledge_int4` | `L231` (`25,000` / `3.28B` / `5.45 h`) | **3.3B `orders=[2,3,4]` + `2x` table + `lr_mult=8`** | **`[2,3,4]`**, `4×64`, `[131072, 196608, 196608]`, `b4` | `71.31 / 68.00` (SD/Hybrid) | `gen=0.78,sw=0.06,facts=0.16` |

---

## Appendix A: Per-Category MC600 & Step Trajectory Breakdown (`MEASURED`)

| Run ID (`Tokens`) | Science (`chat/plain`) | Geography (`chat/plain`) | History (`chat/plain`) | Everyday (`chat/plain`) | Language (`chat/plain`) | Arithmetic (`chat/plain`) | Gate Mean (`hist0+hist1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L30` (`1.0B`, no Engram) | `0.27 / 0.26` | `0.28 / 0.32` | `0.30 / 0.30` | `0.24 / 0.26` | `0.22 / 0.23` | `0.27 / 0.25` | — |
| `L80` (`1.0B`, `r128`, no Engram) | `0.30 / 0.28` | `0.28 / 0.28` | `0.29 / 0.32` | `0.21 / 0.22` | `0.24 / 0.24` | `0.24 / 0.25` | — |
| `L110` (`1.0B`, `r128`, `1x`) | `0.31 / 0.23` | `0.29 / 0.32` | `0.32 / 0.34` | `0.24 / 0.24` | `0.20 / 0.23` | `0.25 / 0.25` | `0.4749 (0.3486)` |
| `L150` (`1.0B`, `Tied`, `1x`) | `0.30 / 0.32` | `0.32 / 0.34` | `0.29 / 0.34` | `0.23 / 0.24` | `0.22 / 0.21` | `0.30 / 0.25` | `0.5083 (0.3041)` |
| `L160` (`1.0B`, `r128`, `4x`) | `0.30 / 0.25` | `0.30 / 0.26` | `0.33 / 0.31` | `0.23 / 0.23` | `0.20 / 0.21` | `0.22 / 0.24` | `0.5972 (0.1438)` |
| `L220` (`1.0B`, `Tied`, `1x`, `refined_v3`) | `0.28 / 0.26` | `0.32 / 0.31` | `0.31 / 0.26` | `0.27 / 0.24` | `0.26 / 0.19` | `0.26 / 0.23` | `0.5224 (0.2844)` |
| `L200` (`5.0B`, `Tied`, `1x`) | `0.32 / 0.32` | **`0.32 / 0.39`** | `0.33 / 0.29` | **`0.28 / 0.26`** | **`0.33 / 0.25`** | `0.27 / 0.32` | **`0.3975 (0.4643)`** |
| `L210b` (`5.0B`, `Tied`, `1x`, `knowledge_v1`) | **`0.34 / 0.32`** | `0.31 / 0.31` | **`0.38 / 0.34`** | `0.24 / 0.27` | `0.28 / 0.23` | `0.26 / 0.29` | `0.4383 (0.3779)` |

- **Step trajectory of `L200` vs `L210b` (`MEASURED`):**
  - `L200` (`general=0.92,reasoning=0.08`): MC600 chat `acc_norm` progresses `0.2767` (`s7630`, 1B) $\to$ `0.2833` (`s15260`, 2B) $\to$ **`0.3150`** (`s22890`, 3B) $\to$ `0.3017` (`s30520`, 4B) $\to$ `0.3083` (`s38150`, 5B).
  - `L210b` (`general=0.70,reasoning=0.08,simplewiki=0.06,facts=0.16`): MC600 chat `acc_norm` progresses `0.2767` (`s7630`, 1B) $\to$ `0.2900` (`s15260`, 2B) $\to$ `0.2900` (`s22890`, 3B) $\to$ **`0.3050`** (`s30520`, 4B, free-form `gold_nll = 5.9872`) $\to$ `0.3017` (`s38150`, 5B). Both trajectories confirm that factual accuracy peaks around **3.0B–4.0B tokens (`22,890–30,520` steps)**, matching the `25,000–26,700`-step (`3.28B–3.50B` token, $\le 5.45\text{ h}$) design of `L231`, `L247`, and `L248`.

## Appendix B: Scoped Trainer & Queue Enhancements Verified on Host

1. **In-document left context for 4-gram/5-gram Engram (`orders=[2, 3, 4]`):** [`experiments/t64_quality/document_masked_sampler_v2.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/document_masked_sampler_v2.py), [`experiments/t64_quality/locked_eval_exclusion_sampler_v1.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/locked_eval_exclusion_sampler_v1.py), [`experiments/t64_quality/v2_training_adapter.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/v2_training_adapter.py), and [`experiments/t64_quality/train_t64cs.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/train_t64cs.py) now support optional `left_ctx_len = max(2, max(orders) - 1)` (`default=2` bit-identical to prior behavior) so 4-gram tables (`L243`, `L248`) receive true 3-token in-document prefixes at window position `t=0` without crossing document boundaries.
2. **Engram v2/v3 footprint accounting:** [`experiments/t64_quality/t64cs_hybrid.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py) (`footprint_report`) now includes `byte_report(cfg.engram_v2)` in `run_meta.json` instead of reporting `0` when `use_engram=False` and `engram_v2` is active.
3. **Per-job `engram_lr_mult` override:** [`experiments/t64_quality/queue_english_facts_long_wrx80_v2.py`](file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/experiments/t64_quality/queue_english_facts_long_wrx80_v2.py) accepts optional `"engram_lr_mult"` in `train` overrides (used by `L248` for `2x` table LR scaling).
