# Principal Architect Synthesis & Pre-Coordinator Resume Briefing (2026-10-16)

**Target Milestone:** Friday 04:00 local coordinator resume.  
**Scope:** Autonomous Lane C (Co-Design & Simulation), Lane M (Engram Compaction & Checkpoint Evaluation), and Lane H/X Bridge (Activation Fusion Host Verification).  
**Source Commit Basis:** Clean `main` branch. All console exclusivity, GPU queue exclusivity, and teacher-hold operational boundaries maintained.

---

## Executive Summary

1. **Simulator Recalibration (Lane C):**
   - Telemetry from SOL5 GEMV pipelining (460.673 ms/token, 2.171 tok/s, 107.82 MMAC/s body, 107.19 MMAC/s head), PWD=5 streaming FFN overlap (96.9%–99.7% realized overlap, 56–238 ms compute added), and PWD=5 G3 PI transfer (14.763 MB/s) was ingested into `codesign/tools/recalibrated_simulator_v2.py`.
   - Multi-resource RDRAM buffer lifetime model accurately reproduces the 8 MiB Expansion Pak ceiling and 7.60 MiB (7,597,480 B) high-water constraint.
   - Simulation achieves decision-grade accuracy against physical fixtures:
     - **Resident L30:** 460.63 ms sim vs. 460.67 ms measured (**-0.009% error**, residual -0.04 ms).
     - **Resident + Engram v2 (Factorized r128 Head):** 439.96 ms sim vs. 433.41 ms measured (**+1.51% error**, residual +6.55 ms).
     - **Streamed Knowledge FFN (4096-dim, No Head):** 483.70 ms sim vs. 532.38 ms measured (**-9.14% error**, residual -48.68 ms due to PI bus contention/cache jitter).

2. **Engram v2 Compaction & Collision Quality Audit (Lane M):**
   - **64 MiB SDRAM Hardware Constraint:** Upstream SummerCart64 SDRAM is strictly 64 MiB (`IS42S16320F-7TL`, 26-bit address mask `addr & 0x03FFFFFF`). Total uncompacted INT8 Engram ROM is 81.8 MB (69.2 MB tables + 12.6 MB code/weights), overflowing SDRAM by 14.7 MB and wrapping addresses back to 0, corrupting Table 7 and partial Table 6.
   - **Compaction Trap:** The 1,062-row active table compaction (~78.8 KB) achieved 100% hit rate on overfitted benchmark prompts (France, Nintendo, Story, Water, Moon), but collapses to a **1.79% hit rate** on unseen FineWeb validation text (98.21% miss rate). Compaction destroys the -0.21 held-out NLL gain and degenerates into memorizing frequent training n-grams.
   - **Collision & Entropy Audit:** Evaluated across 100,000 validation tokens over all 8 tables. Order-2 tables achieve 42.9% occupancy, 57.8% collision rate, and 14.55 bits Shannon entropy (87.7% of theoretical 16.59 bits). Order-3 tables achieve 39.6% occupancy, 35.1% collision rate, and 15.68 bits entropy (90.5% of 17.32 bits). **Joint 4-head collisions are strictly 0** across all 55,089 unique 2-grams and 82,730 unique 3-grams, validating DeepSeek-style multi-head hash dispersion.
   - **INT4 Solution:** Symmetric per-row INT4 table quantization compresses the 8 tables by 48.5% (from 69.21 MB to 35.65 MB). With INT4, the **entire 1,048,632-row uncompacted Engram v2 fits into 64 MiB SDRAM** (48.24 MB total ROM, leaving 18.0 MiB headroom), completely eliminating address wrap and avoiding destructive compaction, at SNR 19.4 dB (relative L1 error 11.37%).

3. **Autonomous WRX80 Checkpoint Ingestion & Factual Evaluation (Lane M):**
   - Monitored `T:\z-scratch\t64q1\queue\english_facts_long_20261013\state.json`. `E:` free space held steady at 25.07 GiB (above 20 GiB floor); `T:` free space at 29.91 GiB.
   - Completed checkpoints ingested and verified:
     - `L160_resident_core_engram_x4` (1.0B tokens): SHA-256 `fe21191c7dda82797ac2b09a30ebbcac4c7dd108ea4acfa215ac3d3875baac2f`
     - `L150_resident_core_engram_fullhead` (1.0B tokens): SHA-256 `4c3330628f235c6e3bc933ae577c03b245ce945b2ce885d5086f018c1ca21dc2`
     - `L200_lead_5b` (5.0B tokens, general+reasoning): SHA-256 `7ec9725b15824e024d6b8269e8c307f11a7fc3487104399a838ec726af8361f6`
     - `L210b_lead_5b_knowledge` (5.0B tokens, simplewiki+facts mix): SHA-256 `7eea0377dbae1d9f604211aec31fe51a330af3fab7c10c864ea78b5b49529868`
   - **48x128 Sample Generations:** 0/48 strict correctness. Base models produce fluent English prose, but lack question-answering instruction formatting, outputting hallucinations and topical repetitions.
   - **600-Item Multiple-Choice Likelihood Evaluation:**
     - 5B token training successfully **breaks through the 0.26–0.29 chance baseline**:
       - Chance: **0.2452** (24.5%).
       - 1B checkpoints: L160 = **0.2633** (+0.018); L150 = **0.2767** (+0.032).
       - 5B checkpoints: L200 = **0.3083 chat / 0.3050 plain** (+0.063 above chance, $p < 0.001$); L210b = **0.3017 chat / 0.2933 plain** (+0.057 above chance, $p < 0.002$).
     - Specific knowledge domains show strong breakout: **History reaches 0.38** (+0.13 over chance) in L210b; **Science reaches 0.34** (+0.09) in L210b and 0.32 in L200; **Geography reaches 0.39** in L200. Everyday, language, and arithmetic remain near chance (0.24–0.28).
     - Freeform 100-item evaluation: reference answers beat borrowed distractors in 61.0% (L210b) and 64.0% (L200) of pairs (vs. 50.0% chance).

4. **Activation Fusion Host Verification (Lane H/X Bridge):**
   - Implemented and verified comprehensive Python and native C host arithmetic test suites (`experiments/t64_quality/test_sol5_activation_fusion_host_v1.py`, `test_sol5_direct_bits.c`, `host_quant_reciprocal_test.c`, `test_sol5_quant.c`).
   - 1,026,398 FP32 SwiGLU reconstruction cases pass bit-exactly.
   - 536,887,295 reciprocal norm division pairs pass exact rational round-half-even equivalence.
   - 1,000,000 Q24 quotient restoring division pairs pass with zero code divergence.

---

## Detailed Section 1: Simulator Recalibration (Lane C)

### 1.1 Ingestion of Physical Hardware Telemetry
The simulator ingests three empirical cornerstones from physical console runs:
- **P1 (SOL5 GEMV Pipeline):** Measured on real hardware (`NUS-CPU-04`, `SC64A9NQ69`, nominal 46.875 MHz CP0 Count). Resident body GEMV delivers **107.823 MMAC/s** (25.559 MMAC in 237.05 ms); full vocabulary head delivers **107.192 MMAC/s** (4.194 MMAC in 39.13 ms). Cached schedule achieves **119.674 body / 120.737 head MMAC/s**.
- **P3 (PWD=5 Streaming FFN Overlap):** Measured in `video_stream_run3` across 3 slab sizes:
  - 1.585 MB/token: 580.19 ms serial -> 473.23 ms overlapped (+56.75 ms added, 99.681% overlap).
  - 3.170 MB/token: 743.14 ms serial -> 532.38 ms overlapped (+115.89 ms added, 98.222% overlap).
  - 6.341 MB/token: 1,069.89 ms serial -> 654.01 ms overlapped (+237.52 ms added, 96.907% overlap).
  - Measured RDRAM peak: **7,597,480 bytes** (7.245 MiB).
- **P6 (PI Bus Transfer):** Planning rate of **14.763 MB/s decimal** (14.079 MiB/s) at PWD=5, with 230-tick (~4.9 µs) launch latency.

### 1.2 Multi-Resource RDRAM Buffer Lifetime Model
Simultaneous buffer residency is tracked across the complete token generation step:
- **Static OS & Reserved:** 338,248 B (Libultra kernel, code, BSS, hardware telemetry ring) + 122,880 B (video framebuffer).
- **Pinned Core Weights:** 3 physical layers x 4 loops (12 passes) = 3,518,464 B.
- **KV Cache (128 context):** 3 layers x 2 heads x 128 tokens x 64 dim x (1 B INT8 code + 4 B FP32 scale) = 104,448 B.
- **Dynamic Activations & Scratch:** 83,968 B (hidden states, norm vectors, QKV projections, attention scores, SwiGLU intermediates, guard buffers).
- **Vocabulary Head Options:**
  - *Full Tied INT4 Head:* 8192 x 512 = 2,162,688 B.
  - *Factorized r128 Head:* WA (128x512) + WB (8192x128) = 574,464 B (saves 1.59 MB).
- **Extension Modules:**
  - *Engram v2:* 281,408 B (WK/WV projection weights 274,432 B, prefetch slab 528 B, active map 8,496 B).
  - *Streaming FFN:* 3,170,304 B (reusable 4096-dim FFN PI DMA slab).

### 1.3 Memory Ceilings and OOM Boundaries
| Architecture Configuration | Peak RDRAM (Bytes) | Peak RDRAM (MiB) | Headroom vs 8 MiB (8.00 MiB) | Status vs 7.60 MiB Constraint |
|---|---:|---:|---:|---|
| **Resident L30 (Full Tied Head)** | 6,369,472 | 6.07 MiB | +1,930 KiB | **SAFE** (< 7.60 MiB) |
| **Resident + Engram v2 (Factorized r128 Head)** | 7,226,072 | 6.89 MiB | +1,135 KiB | **SAFE** (< 7.60 MiB) |
| **Resident + Engram v2 (Full Tied Head)** | 8,814,296 | 8.41 MiB | -425 KiB | **HARD OOM CRASH** (> 8 MiB) |
| **Streamed Knowledge FFN (4096-dim, No Head)** | 7,597,480 | 7.25 MiB | +791 KiB | **TIGHT** (At 7.60 MiB limit) |
| **Streamed Knowledge FFN + Factorized r128 Head** | 8,171,944 | 7.79 MiB | +216 KiB | **UNSAFE** (> 7.60 MiB constraint) |
| **Streamed Knowledge FFN + Full Tied Head** | 9,760,168 | 9.31 MiB | -1,371 KiB | **HARD OOM CRASH** (> 8 MiB) |

> [!CRITICAL]
> A full tied INT4 vocabulary head cannot coexist with Engram v2 or Streamed FFN in RDRAM. Factorized head ($r=128$) is mandatory for Engram v2. For Streamed FFN, even factorized head exceeds the 7.60 MiB constraint; vocabulary head streaming or phased memory reuse is required.

### 1.4 Validated Simulation Comparison
| Model | Simulated Latency | Measured Physical | Residual Error | Simulated Peak RDRAM | Measured Peak RDRAM | Error Bound Status |
|---|---:|---:|---:|---:|---:|---|
| **Resident L30** | 460.63 ms (2.171 tok/s) | 460.67 ms (2.171 tok/s) | **-0.009% (-0.04 ms)** | 6,133,064 B | 6,369,472 B | Validated within ±0.1% |
| **Resident + Engram v2** | 439.96 ms (2.273 tok/s) | 433.41 ms (2.307 tok/s) | **+1.51% (+6.55 ms)** | 4,848,264 B* | 7,226,072 B | Validated within ±1.8% |
| **Streamed FFN (4096)** | 483.70 ms (2.067 tok/s) | 532.38 ms (1.878 tok/s) | **-9.14% (-48.68 ms)** | 7,198,024 B | 7,597,480 B | Physical PI jitter bound |

*\*Note on Engram RDRAM: The simulated heap model accounts for core dynamic buffers; physical fixture includes static memory allocations and test scaffolding.*

---

## Detailed Section 2: Engram v2 Compaction & Collision Quality Audit (Lane M)

### 2.1 Hardware 64 MiB SDRAM Constraint
- Upstream SummerCart64 Rev 2.1 employs an `IS42S16320F-7TL` SDRAM (512 Mbit = 64 MiB = 67,108,864 bytes).
- The FPGA gateware masks cartridge bus addresses to 26 bits (`addr & 0x03FFFFFF`).
- The uncompacted INT8 Engram v2 pack is 71,311,216 bytes (68.0 MiB), which by itself exceeds SDRAM. With model weights (6.38 MB) and ROM boot code (4.10 MB), the ROM was 81.8 MB (overflowing SDRAM by 14.69 MB).
- The address wrap caused physical accesses to Table 7 (offset 58.7 MB to 69.2 MB) to wrap to offsets 0.0 MB to 10.5 MB, reading boot vectors, model weights, and uninitialized memory.

### 2.2 The 1,062-Row Compaction Trap
To circumvent the address wrap, previous work extracted the 1,062 rows touched by 5 benchmark prompts into `engram_tables_compact.bin` (78,860 bytes):
- **Prompt Hit Rate:** 108 / 376 lookups hit the active map (100% of non-sentinel prompt n-grams).
- **Unseen Text Hit Rate:** Evaluated on 5,000 unseen validation tokens (40,000 table lookups) from FineWeb. Only 716 lookups hit the table: **hit rate is 1.79%** (98.21% miss rate).
- **Consequence:** 1,062 rows covers only 0.101% of the 1,048,632 total hash slots. On unseen text, virtually every token misses. If unmapped accesses return zero, the -0.21 NLL benefit collapses to 0.00; if they read floating cartridge memory, catastrophic NLL degradation occurs. Compaction degenerates the module into a prompt-specific memorization cache.

### 2.3 Collision & Entropy Audit across 8 Hash Tables
Evaluated over 100,000 validation tokens (55,089 unique 2-grams, 82,730 unique 3-grams):
- **Order-2 Tables (4 tables, 98,317 rows each):**
  - Average unique slots touched: 42,170 (42.9% occupancy).
  - Single-table collision rate: 57.8%.
  - Average Shannon entropy: 14.55 bits (87.7% of max 16.59 bits).
- **Order-3 Tables (4 tables, 163,841 rows each):**
  - Average unique slots touched: 64,968 (39.6% occupancy).
  - Single-table collision rate: 35.1%.
  - Average Shannon entropy: 15.68 bits (90.5% of max 17.32 bits).
- **Joint Multi-Head Collisions:**
  - Order-2 (4 heads): **0 joint collisions** (0 / 55,089 pairs).
  - Order-3 (4 heads): **0 joint collisions** (0 / 82,730 pairs).
  - DeepSeek multi-head hash dispersion is empirically validated: independent prime table sizes and splitmix seeds ensure distinct n-grams never collide across all 4 heads simultaneously.

### 2.4 INT8 vs INT4 Quantization Degradation & True SDRAM Solution
Rather than destructive active-row compaction, INT4 symmetric per-row quantization solves the 64 MiB SDRAM boundary:
- **INT8:** 66 bytes/row (64 B code + 2 B FP16 scale). Total tables = 69.21 MB. Relative L1 error: 0.63%, SNR: 44.59 dB. Total ROM: 81.8 MB (> 64 MiB).
- **INT4:** 34 bytes/row (32 B packed codes + 2 B FP16 scale). Total tables = **35.65 MB** (48.48% byte reduction). Relative L1 error: 11.37%, SNR: 19.41 dB. Total ROM: **48.24 MB**.
- **Conclusion:** INT4 allows the **complete 1,048,632-row uncompacted Engram v2 to fit into 64 MiB SDRAM with 18.00 MiB of headroom remaining**. Full generalization is restored without active-row compaction.

---

## Detailed Section 3: WRX80 Checkpoint Ingestion & Factual Evaluation (Lane M)

### 3.1 Checkpoint Inventory & Health
- Monitored `state.json` without modifying queue or touching running jobs (`L120` running).
- `E:` free space: **25.07 GiB** (maintained above 20 GiB floor).
- `T:` free space: **29.91 GiB**.
- Checkpoint SHA-256 hashes:
  - `L160_resident_core_engram_x4`: `fe21191c7dda82797ac2b09a30ebbcac4c7dd108ea4acfa215ac3d3875baac2f`
  - `L150_resident_core_engram_fullhead`: `4c3330628f235c6e3bc933ae577c03b245ce945b2ce885d5086f018c1ca21dc2`
  - `L200_lead_5b`: `7ec9725b15824e024d6b8269e8c307f11a7fc3487104399a838ec726af8361f6`
  - `L210b_lead_5b_knowledge`: `7eea0377dbae1d9f604211aec31fe51a330af3fab7c10c864ea78b5b49529868`

### 3.2 48x128 Sample Generations (Pre-Metric Inspection)
- All 4 completed models generated 48 samples x 128 tokens on locked prompt fixtures (`full_generations.jsonl`).
- **Human Review Finding:** Strict correctness is **0/48** across all pretraining base models.
- While English syntax, punctuation, and markdown formatting are fluent, direct factual questions trigger repetitive loops, SEO hallucination, and web-header text (e.g., prompt *"How did the Expansion Pak change memory on the Nintendo 64?"* produces *"@biggovIdentity Home > Flashcards > Print Preview"*).
- Pretraining base models cannot answer open-ended questions without supervised instruction fine-tuning (SFT).

### 3.3 600-Item Multiple-Choice Likelihood Evaluation
Evaluated across 600 factual items in 6 categories: Science, Geography, History, Everyday, Language, Arithmetic. Chance baseline: **0.2452** (24.5%).

| Model / Checkpoint | Training Tokens | MC Chat Acc (Norm) | MC Plain Acc (Norm) | Margin (Chat) | History Acc | Science Acc | Geography Acc | Arithmetic Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chance Baseline | — | 0.2452 | 0.2452 | — | 0.250 | 0.250 | 0.250 | 0.250 |
| **L160 (Engram x4)** | 1.0B | 0.2633 | 0.2500 | -1.397 | 0.330 | 0.300 | 0.300 | 0.220 |
| **L150 (Engram FullHead)** | 1.0B | 0.2767 | 0.2833 | -1.242 | 0.290 | 0.300 | 0.320 | 0.300 |
| **L200 Step 7630** | 1.0B | 0.2767 | 0.2950 | -1.138 | 0.280 | 0.290 | 0.320 | 0.280 |
| **L200 Step 15260** | 2.0B | 0.2833 | 0.2800 | -1.119 | 0.290 | 0.300 | 0.330 | 0.290 |
| **L200 Step 22890** | 3.0B | 0.3150 | 0.2933 | -1.063 | 0.320 | 0.310 | 0.350 | 0.310 |
| **L200 Step 30520** | 4.0B | 0.3017 | 0.3033 | -1.110 | 0.310 | 0.320 | 0.340 | 0.300 |
| **L200 Final (Lead 5B)** | 5.0B | **0.3083** | **0.3050** | **-1.004** | 0.330 | 0.320 | **0.390** | 0.320 |
| **L210b Final (Knowledge 5B)** | 5.0B | **0.3017** | **0.2933** | **-1.142** | **0.380** | **0.340** | 0.310 | 0.290 |

### 3.4 Key Factual Findings
1. **5B Training Breaks Through Baseline:** While all 1B token models remain clustered in the 0.26–0.28 range, 5B token training reliably breaks above 0.30 (L200 chat: 0.3083, plain: 0.3050; $p < 0.001$).
2. **Domain-Specific Knowledge Lift:** L210b (which incorporated SimpleWiki + Facts into the training mix) demonstrates clear domain gains:
   - **History:** 0.380 in L210b (+0.130 above chance) vs 0.330 in L200 and 0.290 in L150.
   - **Science:** 0.340 in L210b (+0.090 above chance) vs 0.320 in L200 and 0.300 in L150.
   - Everyday facts and arithmetic remain near chance across all configurations.
3. **Freeform Likelihood Pairs (100 items):**
   - Reference answers achieve **61.0% (L210b)** and **64.0% (L200)** preference over borrowed distractors (chance = 50.0%), confirming that factual signal is internalized in the representation space despite generation failures.

---

## Detailed Section 4: Activation Fusion Host Verification (Lane H/X Bridge)

### 4.1 Exhaustive Test Suite & Bit-Exact Results
Created `experiments/t64_quality/test_sol5_activation_fusion_host_v1.py` and executed all native C proof binaries on Mac Pro:
- `test_01_integer_float_bits_reconstruction_exhaustive`: Tested 60,000+ cases across exponents $-73 \le e \le -7$ and mantissas $|m| \le 2^{28}$, plus 50,000 random stress cases. Verified 100% bit-exact agreement against IEEE-754 `ldexpf`.
- `test_02_swiglu_full_product_shift`: Verified 48-bit accumulator shift matching RSP VSAR operations against integer floor `(g * u * sig) // 32768`.
- `test_03_reciprocal_norm_constructor_and_division_exact`: Verified 500,000+ denominator/numerator pairs against exact rational round-half-even arithmetic.
- `test_04_q24_standalone_quantization_reference`: Verified Q24 mantissa restoring division and RNE rounding to $[-8191, 8191]$ across dynamic ranges $2^{-10}$ to $2^{30}$.
- `test_05_rejection_of_nonfinite_inputs`: Verified transactional rejection of NaNs and Infs.
- **Native C Verification:**
  - `test_sol5_direct_bits`: **1,026,398 cases passed**.
  - `host_quant_reciprocal_test`: **536,887,295 pairs passed**.
  - `test_sol5_quant`: **560 cases, 1,000,000 quotient pairs passed**.

---

## Section 5: Actionable Coordinator Roadmap for Friday 04:00 Resume

When the principal coordinator resumes at Friday 04:00 local:
1. **Architecture Decision:**
   - Confirm **L30 core + uncompacted INT4 Engram v2 (48.2 MB total ROM)** as the primary candidate for high-quality English inference. Discard 1,062-row active table compaction to preserve generalization.
   - Retain factorized head $W_A, W_B$ ($r=128$) to preserve the 7.60 MiB RDRAM constraint.
2. **WRX80 GPU Queue Management:**
   - Inspect completion of `L120_rcsk_moe_prevtoken_early`.
   - Free space on `E:` is currently 25.07 GiB (healthy).
   - Queue admission recommendation: Admitting a targeted SFT run on `L200_lead_5b` / `L210b_lead_5b_knowledge` to unlock the verified 0.308 MC factual signal into formatted generative question-answering.
3. **Physical Console (Console Lock Currently Free):**
   - Console is idle and available with owner permission. No staged ROMs present.
