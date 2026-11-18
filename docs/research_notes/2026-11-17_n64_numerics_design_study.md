# N64 numerics design study — final synthesis (Falcon-H1-Tiny-90M primary)

**Done: saturated, 180 sources, M1+M2 fired.** Epic b-5fbif; feeds b-5fbif.4 (RDP), .5 (CPU path), .6 (RSP kernels), .7 (formats). Primary model Falcon-H1-Tiny-90M-Instruct ([owner decision](2026-11-console-model-decision.md)); Monad numbers are comparison evidence. The pass-44 working draft (all literature detail, 25-row legacy landscape) is archived at [archive/2026-11-17_n64_numerics_design_study.pass44-working-draft.md](archive/2026-11-17_n64_numerics_design_study.pass44-working-draft.md); source excerpts live in the lane folder `lanes/t64-numerics-design/sources/` (S1–S181).

Labels: **[PHYS]** console measurement; **[EMU]** emulator/profile; **[TICK]** Tick simulation or Tick-style projection from Tick constants; **[PROJ]** my arithmetic from stated inputs; **[PC]** host evaluation of N64-exact arithmetic (`rsp_numerics.py`/`n64_sweep.py`), not a console run; **[LIT]** literature/manual.

## Independent Falcon-first audit — 2026-11-18 (supersedes the older resident-model conclusions below)

**Decision hierarchy.** The owner's current choice is **Falcon-H1-Tiny-90M-Instruct, W8 g32 GPTQ body, tied W8 *row* embedding/head, SD streamed**. It is a quality-first *candidate*, not an all-resident, timed RSP implementation. The historical B0/B1 resident-W4 allocation and its 3,742/4,173 ms comparisons below are **alternatives only**, not the selected plan; the historical 24-format table is not the current Tick engine. [Owner decision](2026-11-console-model-decision.md); [Falcon ctx64 host study and corrected Tick](2026-11-18_falcon_n64_quant_analysis.md); [actual SD-sector traffic](2026-11-18_falcon_w8_candidate_traffic.md). This independent pass did not run the N64, SC64, model serving, or a Falcon quality sweep.

**Evidence hierarchy:** [PHYS] isolated console probe; [PC] CPU-side model/quantization emulation; [EMU] emulator behavior (not speed on silicon); [SIM-TICK] simulator partial timing; [PROJ] explicit arithmetic; [LIT] external primary source. A silicon RSP cycle count does not prove a correct end-to-end Falcon layer, and a PI rate conversion does not measure SD service.

### Audit of the seven owner questions

| Question | Source-backed correction / numerical constraint | Falcon disposition and decisive proof |
|---|---|---|
| **1. VR4300, cache, PI, SP DMA** | The corrected 3-repeat console run, not the initial one, is authoritative: cached warm LD **269.66 MB/s** unchanged under +PI+SP; CDE SD **67.90 solo / 28.53 loaded**, CDE+writeback **40.19 / 20.88**, cached line fill **36.22 / 22.47**; cold LD **33.07 / 18.37**; direct cart LW and CPU DMEM access return **invalid data** during competing PI/SP DMA. The CPU must perform cache writeback/invalidate on DMA ownership changes; CDE does not grant coherent access. SP DMA idle **365.53 MB/s**, slowing markedly under simultaneous CPU RDRAM streams; old Tick's 65.6 MB/s is retired. [PHYS, [merged CPU probe](2026-11-17_cpu_data_path_probe.md); [SGI memory manual](https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro03/03-06.htm)]. | Keep CPU on scalar activations, scheduling, cache-line ownership, sampling and *measured* non-weight attention; never decode the bulk Falcon weight stream without a CPU cyc/code plus end-to-end contention test. The **3.739 bits/code W4 entropy** and ~50/152 ms possibility are **Monad [PC]/[PROJ]**, not Falcon evidence. The existing CPU W4→Q15 **3,547 ticks per 8×128 slab** is [PHYS], but extrapolating it to Falcon is [SIM-TICK]. |
| **2. RDP / TLUT / combiner** | CI8 occupies ~2 KiB palette and ~2 KiB indexed TMEM; CI4 has 16 palette choices, and copy/one-cycle rasterization returns **framebuffer pixels**, not values already in RSP DMEM. RDRAM reads, frame writes, alignment, coherency and SP DMA are extra. Crucially, the **2026-11-18 physical TLUT probe did run and failed**: CI8/CI4 copy and one-cycle returned zero output with **16,384/16,384 mismatches** per row; combiner probe did not complete. Measured throughput for failed output is *not* valid decoding throughput. [PHYS, [console microbench](2026-11-17_console_quant_microbench.md); [N64 TMEM](https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro12/12-04.htm), [CI/TLUT](https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro13/13-08.htm), [timing harness](https://github.com/Thar0/RDP-Timing-Tests)]. | **Zero performance credit.** First correct the texture setup/framebuffer oracle and queue teardown offline, then repeat *authorized* bit-exact readback under PI+SP contention. Only a passing readback plus end-to-end RDP→RDRAM→DMEM budget can authorize 2D VQ/CI8 codebooks. Combiner/blender are not arbitrary signed GEMV; CI4/CI8 2-bpw quality is unmeasured on Falcon. |
| **3. LPV/LUV, 48-bit ACC, rotations/low-rank** | LPV signed byte→high bits and LUV unsigned byte→shifted lane are loading/representation primitives, not two independent 8-bit MAC lanes. **VMUDH/VMADH accumulate signed products shifted left 16 into the 48-bit ACC**; thus the effective signed unshifted dot read through separate VSAR slices has a **32-bit** window. A 1,536-term Q15×Q15 *unshifted* sum may fit 48 bits but its VMUDH-shifted representation does **not**; the historical claim below is wrong. For a worst-case full-range pair, each shifted product is ~2^46 raw, so >2 aligned positive products can overflow the signed accumulator. Per-group headroom, periodic partial extraction, exact signed VSAR reconstruction and 64-bit host oracles are mandatory. [SGI RSP guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf); [open instruction semantics](https://github.com/Dillonb/n64-resources/blob/master/rsp.md); [`rsp_numerics.py` scalar references](../../experiments/quant_sweep/rsp_numerics.py). | Preserve the calibrated high-nibble/ACC contract, and benchmark separate LPV/LUV on signed/zero-point inputs. QuaRot/SpinQuant/SignRot are **[LIT] large-transformer proxies**, not proven free or lossless on Falcon Mamba2; the 2.14 ms activation-Hadamard price is an *analytic floor*, not a physical latency. Low-rank residual branches cost actual bytes and two GEMVs; compare against equal-byte W6 only after Falcon held-out/free-run tests. |
| **4. FP4, BFP, nonuniform W4** | The 27 current `FORMATS` entries include `bfp4_e3_g16/g32`, `bfp3_e3_g16`, `nf4_g32`, `nf3_g32`, `w4c3_g32` and `c4_g16/g32`; these are **distinct from native NVFP4/MXFP4 encoding and scale metadata**. The physical `w4_bfp` kernel is **4.140 cyc/8**, `w4_cmp` **7.170 cyc/8** and both are exact for their *bench oracle*, but neither is proof of the host `bfp4_e3_*` or cubic-codebook maps on Falcon. NF4, FP4 and codebooks require an explicitly costed RSP decode path; copy-mode TLUT is not yet usable. [physical microbench](2026-11-17_console_quant_microbench.md); [OCP MXFP4 specification](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf); [QLoRA NF4](https://arxiv.org/abs/2305.14314); [any4](https://arxiv.org/abs/2507.04610); [GPTVQ](https://arxiv.org/abs/2402.15319). | **Test, do not adopt:** Falcon GPTQ `w4c3_g32` vs uniform GPTQ and NF4 at equal bits, scales and head. The better Monad KL (0.1149 vs 0.1419) is a **[PC] proxy**, and Falcon companded **RTN** (KL 0.3940) is not a cubic-GPTQ confirmation. Require integer-level/oracle agreement, real RSP cyc/8 and a complete metadata packer. |
| **5. W3/W2/ternary, QAT, packing** | Latest *physical* exact microkernels: `w4_xd` **1.583 cyc/8**, `w3_vcc` **6.952**, `t_vcc` **7.083**, `t5_bat` **2.905**; old `w4_grouped` 2.788 and `w4_serial` 4.912 were **inexact**. Legend of Elya's 9.99 ternary cycles/8 was an **emulator-specific, different kernel/layout**, not a universal silicon floor. [physical microbench](2026-11-17_console_quant_microbench.md); [Legend of Elya source](https://github.com/Scottcjn/legend-of-elya-n64). Falcon **W3 g32 GPTQ / W8 head KL 1.3982** on the host, while W6 reaches **0.0247** and W8 **0.0020** at ctx64; no viable Falcon W2/ternary QAT receipt exists. Monad 600-step QAT remains a proxy only. [Falcon study]. | Speed feasibility of low-bit unpack no longer implies acceptable **Falcon quality**. Park W2/ternary whole-model and 5-trit dense packing unless longer Falcon QAT and exact host/RSP maps pass. Explore **Falcon-measured** per-projection W3 sparsity, sign/bitmap layouts and sensitivity-ranked mixed bits without assuming Monad q/o tolerances. Primary algorithm controls: [ParetoQ](https://arxiv.org/abs/2502.02631), [QuIP#](https://arxiv.org/abs/2402.04396), [AQLM](https://arxiv.org/abs/2401.06118), [QTIP](https://arxiv.org/abs/2406.11235). |
| **6. Packed dots, MPEG and opcode fences** | 16-bit lanes have one signed 16×16 product datapath per lane per multiply instruction, not an automatic parallel pair of 8-bit products; packing adds cross terms, sign extraction and guard-bit compromises. VSAR selects ACC_HI/MD/LO separately, VCC flags+VMRG select ternary values; LPV/LUV/LQV, VMUD*/VMAD*, VMULF/VMACF, VADD/VSUB, VAND/VOR/VXOR, VLT/VEQ/VGE/VCH/VCL/VMRG, VSAR and DMEM/SP-DMA form the actual kernel toolkit, subject to VU latency and 4 KiB DMEM/IMEM scheduling. **MPEG VMULQ/VMACQ/VRNDP/VRNDN are now silicon-tested**: 6/6 matched Ares, **1.061 cyc/op** [PHYS], contradicting the older 'emulator only' claim. [RSP guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf); [microbench](2026-11-17_console_quant_microbench.md). | Adopt verified `w4_xd` as the W4 exactness/performance control; retain `t5_bat`, `w3_vcc`, `w4_cmp` and `w4_bfp` as isolated controls. MPEG availability alone buys **0 projected ms** without a benefiting kernel and quality proof. Report instruction issue/latency, DMA stalls, DMEM bytes, full accuracy and cycles/8 *per kernel*, not a guessed multi-product throughput. |
| **7. Falcon attention KV and Mamba2** | At ctx64, Falcon FP16 KV **0.75 MiB**, 16-bit Mamba state **2.25 MiB** (plus conv state/buffers). [PC] **FP16 KV free/TF 87.11/94.53%** vs unscaled Q15 **1.30/51.82%** and INT8 **57.81/92.58%**, each against the same windowed-FP32 reference; the **scaled** `q15_h64` result reported for *Monad* is *not a Falcon test*. The ≤20 ms KV saving claim is a **[PROJ]** upper-bound heuristic, not a reliable full-token speedup. [Attention/KV study](2026-11-17_attention_context_limits.md). | **Keep FP16 KV until Falcon per-head-scaled Q15, K16/V8, and INT8 can be compared on identical 64-token free-run trajectories**, with scales/packing/dequant and live RDRAM occupancy priced. Mamba2 `in_proj`/`out_proj` are streamable linears; the depthwise **conv1d**, `A/D/dt`, gate, normalization and recurrent **SSM state update** are *not* generic GEMVs. Keep FP16/FP32 recurrence control, measure 64-step state drift and conv parity before lowering; [Falcon-H1 official configuration](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/blob/main/config.json), [Quamba2](https://arxiv.org/abs/2503.22879). |

**Priority correction:** Falcon W8 is **nonresident**. Current abstract W8 g32/W8-row plan: **95,966,336 B, 4,929.45 ms PI + 332.18 ms Mamba + 431.80 ms attention = 5,693.43 ms/token [SIM-TICK partial]**, with RSP/PI overlap and unpriced SD commands, full image, norms and head-selection. The *different* held raw-SD candidate requests **103,199,232 B of sectors/token**, uses synchronous SD reads and scalar CPU GEMV; its **~5.30 s** PI-rate conversion is [PROJ], **not** observed SD throughput. The historical `584.28 ms per bpw + 1,096.2` resident price includes superseded attention/Mamba accounting; do not add it to the new 5,693.43 result or infer physical latency. Current `SP_DMA_BYTES_PER_S` is **365.53e6** with +PI slowdown **1.0785**, not 65.6e6. [SIM-TICK source](../../experiments/quant_sweep/tick_falcon.py); [SD traffic](2026-11-18_falcon_w8_candidate_traffic.md); [CPU probe](2026-11-17_cpu_data_path_probe.md).

## Bottom line (historical resident-W4 synthesis; current decisions above supersede)

1. **The system is PI-bound, so ms/token is a function of bytes, not format.** Falcon ms/token ≈ 584.3 × mean bpw + 1,096.2 [TICK] (PI 2.4078 COUNT ticks/B; Mamba2 332.2 + attention 764.0 fixed). Any format whose kernel stays under the RSP budget of **bpw × 3.21 RSP cycles per 8 MAC** costs the same per byte. Numerics work is therefore a quality-per-byte problem.
2. **RSP has 5× slack at W4.** Physical W4 grouped slab is 2.79 cyc/8 MAC vs 14.54 budget; W8 LPV 1.44 vs 27.38 [PHYS microbench]. The slack buys decode work (companding, rotation, low-rank) for free in ms/token.
3. **Capacity, not speed, binds the bit allocation.** 60 MB SDRAM weight budget → mean ≤ 5.267 bpw. The tied embedding/head at W8 g32 (required: Falcon head-at-W4 KL 1.40 vs 0.74 [PC]) consumes the headroom: everything else must average 4.53 bpw. Realistic baseline B1 = W4 g32 + W8 head = **4,172.7 ms/token** [TICK]; all-W4 B0 = 3,742.4 (checked-in Tick `w4_g32_rsp` 3,725.4).
4. **Best new format: in-lane cubic companded int4 (`w4c3_g32`).** Computes an NF4-like grid with 4 VU ops per 8 weights and no LUT; Monad KL 0.1149 vs int4 0.1419 vs NF4-LUT 0.1006, top-1 0.824, prompt match 0.417 (best W4 row) [PC]. Same bytes as W4 g32 → 0 ms/token cost. Added to `rsp_numerics.py`; Falcon test is the next step.
5. **Sub-4-bit fails at this scale.** Monad W3 KL 0.78, W2 4.18, ternary 6.87; 600-step QAT self-distill only reaches 1.66/3.17 [PC]. Falcon W4 is already 2.9× worse than Monad (GPTQ KL 0.407 vs 0.142). Use W3 only on tolerant matrices (q/o) to fund W6/W8 elsewhere.
6. **CPU should not decode weights.** CPU W4→int16 dequant costs 6.93 CPU cyc/weight [PHYS] vs 2.4 available at the PI rate; measured code entropy leaves only 0.26 bpw to gain (W4 GPTQ 3.739 bits/code; NF4 3.963) [PC] → ≤152 ms ceiling, ~50 ms reachable. Reject entropy coding and CPU dequant.
7. **RDP is an unproven option, not a plan.** CI8 TLUT 2D-VQ (two int8 per 16-bit palette entry, 4.06 bpw) could save ≤273 ms if copy-mode TLUT outputs exact raw bytes at ≥20 M lookups/s under PI+SP load; credit 0 until the probe passes.
8. **KV: keep 16-bit, but RSP-native.** Falcon INT8 KV hurts free-run agreement (57.8% vs 87.1%) [PC]; Falcon ctx64 KV is only 0.75 MiB (≤~20 ms to gain [PROJ]). Use Q15 with per-head scale (`q15_h64`: Monad KL 0.0000 [PC]) instead of FP16, which the RSP cannot multiply natively.
9. **Exactness contract is mandatory and free:** high-nibble lane position, calibrated row headroom, exact ACC read. Violations cost Monad KL 1.34 (nibble at pos0) and 5.67 (no headroom) vs 0.1419 [PC]; exact Q13/Q15 MAC equals float (0.1419 both).

## 0. Historical resident-W4 budget framework (not the current owner-selected W8 plan)

| Quantity | Value | Label |
|---|---|---|
| PI cart→RDRAM | 2.4078 COUNT ticks/B = 19.47 MB/s; holds 18.4–19.2 MB/s under CPU and SP DMA load | [PHYS] cpu_data_path_probe |
| Falcon formatted matrix params | 90,996,736 (incl. Mamba in/out_proj, tied head once) | [TICK] geometry |
| PI ms per mean bpw | 584.28 ms/token | [TICK] |
| RSP cycles per 8 MAC to stay PI-bound | bpw × 3.21: 2.28→7.32, 2.53→8.12, 3.53→11.33, 4.06→13.04, 4.53→14.54, 6.53→20.96, 8.53→27.38 | [PROJ] |
| CPU cycles available per PI byte | 4.82 (93.75 MHz) → 21.8 CPU cyc per 8 weights at 4.53 bpw | [PROJ] |
| RSP slab costs, cyc/8 MAC | W16 1.43, W8 LPV 1.44, W4 grouped 2.79, W4 serial 4.92 (both W4 rows report errors=1: fix before relying) | [PHYS] console_quant_microbench |
| SP DMA | 2 KiB 287.8 MB/s [PHYS]; 333–359 MB/s idle, 150–208 MB/s under CPU RDRAM streaming [PHYS]; Tick uses 65.6 MB/s × 1.0427 (`quant_decode_cost.py:107`) | Tick is 2.3–5.5× pessimistic: reconcile |
| Capacity | 60 MB weights → ≤5.267 mean bpw; W8 g32 head (16.78M) leaves 4.531 bpw for the other 74.35M params | [PROJ] from decision doc |

The SP DMA discrepancy does not change PI-bound rows (SP DMA is hidden), but it inflates expansion paths (CPU/RDP to Q15), attention/KV and Mamba-state traffic in Tick; the Tick owner should re-anchor `SP_DMA_BYTES_PER_S` to the physical rows.

## 1. VR4300 data paths and CPU roles (b-5fbif.5)

- **Mechanism.** PI DMA streams cart→RDRAM; the CPU sees RDRAM cached (16-B D-cache lines), uncached, or via CACHE Create_Dirty_Exclusive (CDE) stores; SP DMA moves RDRAM↔DMEM; direct CPU access to cart and DMEM exists but is fragile.
- **Measured paths [PHYS, solo → +PI+SP MB/s]:** cached warm LD 267→264; cold LD 33→18; uncached LD 19.1→11.2, LW 9.8→5.6; CDE SD 68→28; uncached SD 37→13. Direct cart LW 4.85 MB/s and **data corrupt while PI DMA runs**; CPU DMEM LW/SW **data corrupt while SP DMA runs**. PI itself is insensitive to CPU load.
- **Cost per 8 MAC.** CPU GEMV 172 CPU cyc/8 MAC (4.36 MMAC/s) [PHYS]; CPU W4→int16 dequant 55.4 CPU cyc/8 weights (3,547 ticks/slab) [PHYS] vs 21.8 available → 2.5× short; Tick prices `w4_cpu_dequant` at 20,209 ms/token for Falcon [TICK].
- **Entropy decode (owner question).** Zero-order entropy of Monad GPTQ g32 codes [PC]: W4 3.739 bits/code (all seven matrix types 3.73–3.75), NF4 3.963, W3 2.765, W6 5.731, W8 7.683. Ceiling if the CPU decoded the whole W4 stream: −0.26 bpw → 152 ms/token [PROJ]. A table-driven decoder needs several CPU cycles per code against 2.4 available per weight, so at most about a third of the stream is decodable → ~50 ms [PROJ]. NF4-style grids are near max-entropy by construction, so entropy coding and companding are mutually exclusive; companding wins on quality. Literature precedent: Nintendo's JPEG library splits CPU Huffman / RSP transforms [LIT [N64 JPEG library](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro25/25-07.html)], which shows the split works but is image-rate, not stream-rate.
- **Exactness.** Lossless codes are exact; risk is integration (PI backpressure, cache coherency).
- **CPU roles that pay:** DMA double-buffer scheduling, embedding row fetch (one 512-value row/token), sampling/top-k, RMSNorm/softmax scalar tails if the RSP is busier, RDP display lists if the RDP probe passes. Never read cart directly or touch DMEM during DMA.
- **Deciding probe:** done for paths (`benchmarks/n64/cpu_data_path_probe`). Only remaining one: table-driven Huffman/rANS decode CPU cyc/code under PI+SP load, and only if capacity relief becomes worth ~0.26 bpw.
- **ms/token:** 0 saved [PROJ]; the value is avoiding regressions.

## 2. RDP as a coprocessor (b-5fbif.4)

- **Mechanism candidates.** (a) **CI8 + TLUT, copy mode:** 8-bit index → 16-bit palette entry read raw (IA16/RGBA16 bit pattern) = two int8 weights → **2D vector quantization** with a 256-entry codebook at 4 bpw code, consumed by the W8 LPV kernel. Variants: entry = 4 nibbles (4D VQ, 2 bpw) or RGBA5551 = 3×5-bit (2.67 bpw). (b) **CI4:** 16-entry palette, 16 palettes → 2D VQ at 2 bpw with per-tile palette select. (c) **1-cycle combiner** `(A−B)×C+D` on ~9-bit channels: a lossy per-texel scale/offset, not a general MAC. (d) Blender: no numeric use found.
- **TMEM.** 4 KiB; CI8 reserves the upper 2 KiB for the TLUT, leaving 2 KiB = 2,048 indices = 4,096 weights per load [LIT manual].
- **Cost.** Copy mode peaks at 4 texels/clock [LIT manual] = 250 M lookups/s at 62.5 MHz; 2D VQ at the PI rate needs 19.5 M lookups/s (8% of peak) [PROJ]. RDRAM adds ~19.5 MB/s index reads + 39 MB/s palette-output writes + 39 MB/s SP DMA reads ≈ 100 MB/s [PROJ], against measured SP DMA sensitivity to RDRAM load (359→150 MB/s [PHYS]). RSP then runs W8 LPV at 1.44 cyc/8 MAC [PHYS]. VI has priority over RDP for RDRAM [LIT RDP-Timing-Tests].
- **Exactness.** Raw palette lookup is exact if copy mode passes TLUT entries bit-for-bit to a 16-bit color image (expected from CI sprite use, unverified on our console); 1-cycle combiner/blender output is lossy.
- **Quality risk.** 2D VQ beats scalar at equal bits [LIT GPTVQ S177]; learned nonuniform codebooks beat int4/NF4 [LIT any4 S179, SqueezeLLM S178]. At 4 bpw the gain over `w4c3_g32` is likely small; the real prize (2–2.7 bpw) is where Falcon is unlikely to survive PTQ.
- **ms/token.** CI8 2D VQ with one palette per 64 Ki-weight tile = 4.06 bpw → 3,469.8 ms, **saves ≤272.6** vs B0 [PROJ]; CI4 at 2.06 bpw → 2,301.3 ms (saves ≤1,441) with high quality risk. **Credited: 0.**
- **Deciding probe (`rdp_ci8_tlut_copy_probe`):** CI8 index texture + 256-entry TLUT → copy-mode TEXRECT into a 16-bit RDRAM image; byte-compare against oracle; DP clock per 1 M lookups alone and with PI+SP DMA streaming; then CI4 and 1-cycle. Pass = bit-exact and ≥20 M lookups/s under load. Host side in parallel: GPTVQ-style 2D codebook per tile on Falcon vs `w4c3_g32` at equal bytes.

## 3. 8-bit LPV/LUV values in 16-bit lanes (b-5fbif.6/.7)

- **Mechanism.** LPV loads signed byte<<8, LUV unsigned byte<<7 [LIT SGI RSP guide]. VMULF: acc = 2ab + 0x8000, read clamp16(acc>>16); VMUDH/VMADH integer-exact into 48-bit ACC; reading HI:MD through VSAR wraps at 32 bits, so row headroom must be calibrated.
- **Measured [PC, Monad W4 g32 GPTQ]:** float 0.1419 = exact Q13 MAC 0.1419 = acc32 pos12 0.1419; vd16 pos12 0.1435; **vd16 pos0 1.3435; no headroom 5.6718.** Kernel contract: nibble in the high lane position (LPV byte, then low nibble shifted up by VMUDN ×16), calibrated per-row headroom (`hr=cal`), ACC read without wrap.
- **16-bit activations:** Q15 activations are already exact and cost nothing under PI-bound; 8-bit activations would save nothing.
- **Low-rank correction (LQER S180, ResCom):** rank r costs r(m+n)×16 bits: r=16 on 512×1536 = +0.67 bpw → 4,132.1 ms (−389.7) [PROJ]; r=8 → −194.6. RSP work +~4% (hidden). Under the capacity limit the bytes must come from elsewhere, so compare it at equal bytes against upgrading the same matrices to W6.
- **Online Hadamard (QuaRot S175, SpinQuant S181):** FWHT over d is d·log2(d) add/sub; 512-point ≈ 0.4% of a 512×1536 GEMV [PROJ] → 0 ms. QuaRot reports W4 end-to-end and lossless W6/W8 with plain RTN [LIT], which bears directly on Falcon's W8 per-row RTN collapse. For Falcon: absorb residual-stream rotations into RMSNorm/in_proj offline; online Hadamard is needed before `out_proj`/`down_proj`. **Highest-value zero-ms quality lever not yet measured.**
- **Long accumulation in the 48-bit ACC:** Q15×Q15 products are 2^30; a 1,536-term row is ≤2^41, so the 48-bit ACC holds a full row. Group scales still force a per-group epilogue unless the scale is per row (`w8_lpv_row`: Monad KL 0.0057 [PC], vs `w8_g32` 0.0012).
- **Deciding probe:** host Falcon W4 ± Hadamard (QuaRot recipe adapted to the Mamba path) → RSP `fwht_q15` kernel cycles → console logits parity.
- **ms/token:** 0 for all of these; they spend RSP slack.

## 4. Small float / block float / nonuniform codes → Q15 (b-5fbif.6/.7)

- **Measured [PC, Monad, N64-exact, g32 GPTQ]:** int4 0.1419; **NF4 (LUT) 0.1006**; **cubic `w4c3_g32` 0.1149** (65% of the NF4 gain); odd int4 0.1753; block-float `bfp4_e3_g16` 0.2888 (power-of-two group scales cost 2×); `bfp3_e3_g16` 1.6209. Falcon has none of these yet; its int4 GPTQ is 0.4072 and RTN 0.7435 [PC].
- **Mechanism, cubic:** u = code<<12; u2 = VMULF(u,u); u3 = VMULF(u2,u); v = VMULF(u,A) + VMACF(u3,B) with A=20040, B=15104 → levels −32768…27654 (least-squares fit to mirrored NF4; SSE 0.056 vs uniform 0.120). The levels are integer-deterministic, so the RSP reproduces the host grid exactly. Cost projected 2.79 + 4 = ~6.8 cyc/8 MAC vs 14.54 budget [PROJ].
- **Other routes to NF4/FP4:** CPU LUT expansion (Tick 20,237 ms [TICK], reject); RDP CI4→Q15 TLUT (bandwidth fits if §2 passes); VCH/VMRG select tree (~8 VU ops, worse than cubic). FP4 E2M1 / NVFP4 / MXFP4 use non-uniform grids with E4M3 or E8M0 scales [LIT]: the grid can be emulated the same way, and power-of-two scales are a cheap shift, but our block-float result says pow2 scales lose quality. FP8 codes would need a 256-entry LUT and W8 int is already near-lossless (Monad 0.0012, Falcon 0.0022) → no case.
- **Cart bits:** 4.53 bpw (same as `w4_g32`).
- **Quality risk:** low to medium; NF4 is quantile-optimal for normal weights [LIT QLoRA S176]; learned per-row grids (any4 S179) are the next step and can also be fitted to the cubic form per tensor (A,B per matrix: 4 extra bytes).
- **Deciding probe:** Falcon `w4c3_g32` vs `w4_g32` vs `nf4_g32` GPTQ sweep (t64-falcon-quant lane); RSP kernel cycles and exact-level check (t64-numerics-kernels).
- **ms/token:** 0 saved vs B0 (quality gain at equal bytes).

## 5. 3-bit, 2-bit and ternary (b-5fbif.6/.7)

- **Measured [PC, Monad, N64-exact]:** W3 g32 0.782, W3 odd 1.076, W2 odd g32 4.179 / g16 4.123, ternary g64 6.871. QAT self-distillation (600 steps): W2 odd 1.655, ternary 3.166. **PTQ and short QAT both fail model-wide.**
- **Per-type sensitivity [PC, Monad, one type swapped on W4 base 0.136]:** to W3: q 0.155, o 0.148, k 0.189, gate 0.200, up 0.226, v 0.243, down 0.274. To W8: down 0.097, v 0.100, gate 0.106, up 0.114, o 0.128, q 0.126, k 0.129. → q/o tolerate W3; v and down gain most from bits (v is small under GQA, so cheap to upgrade).
- **Literature:** ternary/2-bit need QAT with a substantial token budget (ParetoQ, BitNet b1.58); VQ/trellis codes (QuIP#, AQLM, QTIP) reach usable 2-bit mainly on ≥7B models with fine-tuning [LIT]. Falcon has no open training corpus; self-distillation from fp32 Falcon generations is the only data route.
- **RSP unpack (cost per 8 MAC):** 2-bit fields via LPV + VMUDN shifts + VMADH ≈ 6–7 cyc [PROJ] vs budget 7.3–8.1 (borderline); ternary via VLT/VEQ + VMRG select ±x/0 + VADD saves the multiply, but the published N64 ternary kernel measures 9.99 ARES cyc/8 MAC (int8 7.29) [EMU Legend of Elya] → RSP-bound at 2,914.3 ms rather than 2,427.8 [PROJ]. 3-bit across byte boundaries ≈ 9–11 cyc vs 11.33 budget [PROJ].
- **ms/token if model-wide [TICK-style]:** W3 3,158.1 (+584.3); W2 2,573.8 (+1,168.6); ternary 2,427.8 PI-bound / 2,914.3 RSP-bound. Not reachable at acceptable quality.
- **Use:** W3 on q/o only, to fund W6/W8 on v/down within capacity (net ~0 ms). Deciding probe: Falcon per-type sensitivity sweep (W3/W6/W8 one type at a time on the W4 base).

## 6. Several values per lane, packed dots, MPEG opcodes, instruction inventory (b-5fbif.6)

- **Packed two-products-per-lane:** lane = hi·256 + lo times a Q15 activation gives hi·x·256 + lo·x, and |lo·x| reaches 2^22, overlapping the hi term; separation only works with ≤~7-bit activations plus guard bits (accuracy loss). Since the RSP has 5× slack at W4, packed/cross-term dots buy **0 ms**. Keep `i4x2_packed_dot_cross_terms` only as an existing control; do not build more.
- **MPEG VMULQ/VMACQ/VRNDP/VRNDN:** designed for MPEG dequant rounding; semantics are documented by emulator test suites (n64-systemtest, RustyN64) [EMU/LIT], not by our silicon. No recommended kernel needs them → no conformance work required for this epic.
- **Instructions the recommended kernels need:** LPV/LUV/LQV/LRV/LDV/SQV; VMULF/VMACF (Q15 fractional, companding); VMUDH/VMADH (exact integer MAC); VMUDN/VMADN (shift-up by 2^k, mixed sign); VMUDL/VMUDM (shift-down); VAND/VOR/VXOR (nibble masks); VLT/VEQ/VGE/VCH/VCL + VMRG (select, ternary, clamps); VADD/VSUB/VADDC (FWHT butterflies); VSAR (ACC slices); element selectors for activation broadcast; VRCP/VRSQ (norm/softmax tails). Issue floor is one VU op per 8 lanes with one SU op in parallel; VU results need three intervening instructions [LIT SGI guide].
- **ms/token:** 0.

## 7. KV and recurrent-state formats (b-5fbif.7)

- **Measured [PC, Monad, fp32 weights, ctx64]:** KV `q15_h64` 0.0000, `int8_h64` 0.0002, `int8_pow2` 0.0004, `int6_h64` 0.0034, `int4_g16` 0.0326, `int4_h64` 0.0702, K8/V4 0.0142, K4/V8 0.0544 (keys more sensitive), raw unscaled Q15 2.8425. With W4 weights INT8 KV adds nothing (0.1419 = 0.1419).
- **Measured [PC, Falcon ctx64]:** FP16 free-run 87.1% / teacher-forced 94.5%; INT8 57.8% / 92.6% → **reject INT8 KV for Falcon now.**
- **Bytes:** Falcon ctx64 KV 0.75 MiB at 16 bits; Monad INT8 KV saved 104 ms at ctx64 on a 4 MiB cache [TICK context study] → Falcon ≤~20 ms [PROJ]. Not worth the quality risk.
- **Recommendation:** `kv_q15_h64` (16-bit Q15, one scale per head vector): RSP-native, avoids FP16 conversion ops, lossless on Monad. Confirm on Falcon.
- **Mamba2 state/conv1d:** keep Q15/FP16 (2.25 MiB). State read+write traffic is 14–26 ms at physical SP DMA rates (72 ms at Tick's 65.6 MB/s) [PROJ], so int8 state saves ≤13–36 ms while risking compounding error [LIT feedback-exposure study]. `in_proj`/`out_proj` are ordinary GEMVs and take the weight formats above; Quamba2 [LIT] is the reference for Mamba2 W4A8 channel reordering.
- **Deciding probe:** Falcon host KV sweep `q15_h64`, `int8_h64`, K16/V8 under free-run; then 64-step Mamba state drift Q15 vs FP16.

## Falcon decision ranking and concrete adoption delta (independent review, 2026-11-18)

All quality cells below are **[PC] model-host evaluation**, not silicon; all latency cells are **[SIM-TICK] incomplete model prices** with a tied **W8 row** head at ctx64, not observed decode times. The SD-served W8 implementation is a different service path. Ranks prioritize *verified Falcon answer retention*, then byte feasibility and only then hypothetical speed.

| Priority | Falcon body / tied head | Quality evidence | Partial model ms/token | Δ vs W8 [SIM-TICK only] | Verdict |
|---:|---|---|---:|---:|---|
| **1** | **W8 g32 GPTQ / W8 row** | ctx64 KL **0.0020**, top1 **0.976**, held-out generated-token match **0.857** [PC, 100 items] | **5,693.43** [SIM-TICK]; 95.97 MB abstract weights | 0 | **Owner-selected, nonresident**; complete SD traffic/CPU-vs-RSP and quality receipts |
| 2 | W6 g32 GPTQ / W8 row | ctx64 KL **0.0247**, held-out generated-token match **0.493** [PC] | **4,740.33** [SIM-TICK]; 77.41 MB | +953.10 | Conditional quality/latency compromise; still nonresident at 60 MB |
| 3 | W4 g64 GPTQ + Hadamard / W8 row | older full-context KL **0.1752**; no equivalent ctx64 generated-match receipt | **~3,670** [SIM-TICK lower bound]; rotation **2.14 ms analytic floor** | ≈+2,023 | Research-only resident candidate; quality markedly below W8 |
| 4 | W4 g64 GPTQ / W8 row | older full-context KL **0.5057** [PC] | **3,668.10** [SIM-TICK] | +2,025.33 | Resident, fails current quality criterion |
| 5 | Companded W4 g32 **RTN** / W8 row | older full-context KL **0.3940** [PC], **not** `w4c3_g32` GPTQ | **≥3,787.24** [SIM-TICK partial floor, LUT unpriced] | ≤+1,906.19 | Not selected; compare cubic and NF4 GPTQ on Falcon |
| 6 | W3 g32 GPTQ / W8 row | older full-context KL **1.3982**, 0/30 exact PC prompts [PC] | **3,310.69** [SIM-TICK] | +2,382.74 | Unacceptable model-wide now |
| 7 | W2/ternary/3-bpw allocations | No successful Falcon whole-model QAT measurement; 4-bpw tested allocation had ctx64 KL **9.9229** [PC] | Any “faster” number is a conditional PI/RSP floor | unpriced | Park whole-model, allow only Falcon-tested sensitive/tolerant-layer experiments |
| Control | W16 row / W8 row | older full-context KL **0.0016** [PC] | **9,253.92** [SIM-TICK] | −3,560.49 | Quality control, cannot reside |

The original 22-row ranking immediately below is retained as **historical Monad-proxy/RSP-candidate brainstorming**, not a physical or current Falcon build order. In particular, don't describe W8 head + W4 body as *required*, declare cubic W4 *best on Falcon*, or call scaled Q15 Falcon KV *adopted*. A 60 MB matrix-byte fit does not establish whole-image residency, and no bit-saved ranking can interpolate KL or free-run agreement.

### Unresolved evidence gaps (no silent transfer from proxies)

**Quality:** no Falcon GPTQ `w4c3_g32`/NF4 head-controlled ctx64 run; no full-layer Falcon mixed W3/W6 sensitivity, no successful Falcon W2/ternary QAT, and no Falcon validated scaled Q15 KV, convolution/state drift, sparsity or 64-step recurrence. The published larger-transformer PTQ/QAT, rotation, codebook and low-rank results are **[LIT] proxies**, not a Falcon empirical finding. **Kernel:** the exact 8×128 silicon probes do not cover Falcon W8 g32 scale floor/group epilogue, full-head layout, 4 KiB DMEM streaming, W4 cubic polynomial quantized coefficients, or PI/SP/RDRAM overlap; TLUT probe currently fails exactness. **Service:** current 5,693.43 ms [SIM-TICK] is a partial *PI-overlapped matrix* estimate, not the held synchronous SD/scalar implementation, and full image residency, SD command/sector latency, CPU scalar head cost, missed norm/residual counters and real utilization remain unknown. Track these three gates independently; do not declare a format faster or more accurate until the matching Falcon and physical receipts exist.

### Adopt into the closed b-5fbif.6 kernel evidence / next implementation

1. **Reuse measured exact controls**, not the inexact historic W4 serial/grouped kernels: W8 LPV **1.426**, W8 LUV **1.427**, W4 XD **1.583**, W3 VCC **6.952**, ternary VCC **7.083**, five-trit BAT **2.905**, W4 compand **7.170**, W4 BFP **4.140** physical cycles/8 MAC. The 8×128 microkernel is *not* an end-to-end Falcon layer. At the historical W4 g32 PI budget 14.54 cyc/8, W4 XD uses **10.89%** of that isolated issue budget [PROJ arithmetic], not a measured device utilization. Store exact kernel name, ROM/capture, oracle, full accuracy and DMA footprint together.
2. **Next actual kernel gate:** W8 g32 *group-scaled* body and tied W8 **row-scaled** head, including Falcon shapes `in_proj 1688×512`, `out_proj 512×768`, attention/MLP and `head 32768×512`, under **4 KiB DMEM/4 KiB IMEM** and PI+SP DMA. Confirm numeric equivalence for group-scale rounding, FP16 scale-floor (minimum `2^-14` before cast), nibble placement and accumulator overflow, *then* time on silicon through the console owner. Do not assume the W8 LPV row microbench verifies GPTQ group scales or the full head.
3. **Conditional research kernels:** `w4c3_g32` cubic integer-level oracle (not interchangeable with `w4_cmp`), `nf4_g32`/`c4_g32` lookups with explicit decode and metadata, `w6_g32` packing, and measured `w3_vcc`/`t5_bat` controls. Hadamard/FWHT with load/shuffle/scale included; low-rank r8/r16 branch only with extra bytes accounted. No new packed cross-term or MPEG-only pipeline absent a measured advantage.
4. **Separate Mamba work:** test `mamba_in_proj` and `mamba_out_proj` as matrices; implement `conv1d` four-tap depthwise step and `A/D/dt`, selective-scan, gate and state update as **separate** precision, recurrence and Tick events. Exact 64-step state oracle first; do not reuse a single weight-GEMV cycle constant for recurrent state.

### Adopt into the closed b-5fbif.7 format/allocator evidence

1. Freeze **W8 g32 GPTQ/W8 row + FP16 KV and high-precision Mamba state** as the current quality reference; store 100 ctx64 held-out/30 prompt receipts, full token trajectories, KL, exact/prompt match, saturation, NaNs, calibration and memory/SD traffic separately. Do **not** promote uniform W4, mixed W4/W8, `w4c3`, scaled Q15 KV or rotations on Monad evidence.
2. Enumerate the **27 actual `rsp_numerics.py` IDs** below, and require (a) host tensor-to-code/scale exactness, (b) true packed bits including metadata, padding and tied embedding reread, (c) per-projection Falcon KL and free-run **at same 64-context**, (d) per-format physical kernel receipt **where available**, and (e) current `tick_falcon.py` partial price plus unpriced terms. An equal-byte mixed allocator can be trialed *only after* measured Falcon layer/group sensitivity; first candidate W6 on sensitive Mamba projections, then any W3 on empirically tolerant projections, never carry over Monad q/o selection as fact.
3. The 24-layer Mamba2 state and conv kernels, KV packing, attention and scaled state update must be **priced separately** from its streamed in/out GEMVs. Keep 60 MB/64 MiB capacity distinctions explicit and the held 103.20 MB-sector SD candidate distinct from 95.97 MB abstract matrix plan. Reject a 'resident' plan if nonmatrix assets, DMA bounce, stack, tokenizer or full prompt state cannot fit.
4. **Decision threshold:** change the owner-selected W8 plan only after a specific Falcon mixed plan shows acceptable ctx64 answer retention, real packer/layout and lower *measured* full-token time or a justified simulation interval. The next high-information experiment is a *host-only* Falcon sensitivity and `w4c3_g32`/W6 sweep with W8 row head; console validation remains owned by the console lane.

## Historical ranked candidates (resident B0 basis; not current Falcon decision)


| # | Candidate | Cart bpw | RSP cyc/8 MAC (budget) | ms/token; saved | Quality evidence / risk | Effort | Verdict |
|---:|---|---:|---|---:|---|---|---|
| 1 | Exactness contract: high-nibble position, calibrated headroom, exact ACC read | same | ~0 | same; 0 | Avoids Monad KL 1.34 / 5.67 vs 0.142 [PC] | Low | **Required** |
| 2 | GPTQ instead of RTN on all W4/W8 | same | 0 | same; 0 | Falcon W4 0.743→0.407 [PC] | Low | **Required** |
| 3 | W8 g32 tied embedding/head | +0.737 mean | 1.44 [PHYS] (27.4) | 4,172.7; −430.3 | Head at W4: Falcon KL 1.40 vs 0.74 [PC] | Low | **Required** (defines B1) |
| 4 | `w4c3_g32` cubic in-lane int4 | 4.53 | ~6.8 [PROJ] (14.5) | 3,742.4; 0 | Monad 0.1419→0.1149, prompt match 0.303→0.417 [PC]; Falcon untested | Low-med | **Adopt pending Falcon sweep** |
| 5 | Online/offline Hadamard rotation (QuaRot/SpinQuant) | same | +0.4% [PROJ] | same; 0 | Large W4 gains on other LLMs [LIT S175/S181]; Mamba path adds work | Medium | **Test next (host first)** |
| 6 | Sensitivity-ranked mix: q/o W3 → v/down W6/W8 at equal bytes | 5.27 mean | ≤11.3 for W3 | ≈4,173; 0 net | Monad per-type data [PC]; Falcon sweep needed | Medium | **Adopt as allocator** |
| 7 | Head at W6 g32 instead of W8, freeing 33.6 Mbit for 16.8M params W4→W6 | 5.27 mean | — | ≈4,173; 0 net | Monad W6 whole-model 0.0099 [PC]; head-only untested | Low | **Test** |
| 8 | Low-rank error correction (LQER-style, r=8–16) | +0.33–0.67 | +~4% | 3,937–4,132; −195 to −390 | Near-lossless W4A8 on large LLMs [LIT S180] | Medium | Test at equal bytes vs #6 |
| 9 | W4 g64 on tolerant matrices (capacity relief) | −0.25 per matrix | 4.14 [TICK] | up to +146 if model-wide | Monad g64 0.196 vs g32 0.142 [PC] | Low | Capacity lever only |
| 10 | `kv_q15_h64` (vs FP16 KV) | KV 16 | native | ≈0 | Monad lossless [PC] | Low | **Adopt** (confirm Falcon) |
| 11 | RDP CI8 TLUT 2D VQ | 4.06 | 1.44 + RDP | 3,469.8; ≤+272.6 | GPTVQ/any4 [LIT]; unmeasured | Very high | Probe only; 0 credited |
| 12 | NF4 via LUT (CPU or RDP CI4→Q15) | 4.53 | CPU 157.8 CPU cyc [TICK] | 20,236.9 CPU path | Best W4 KL on Monad 0.1006 [PC] | High | Superseded by #4 unless RDP passes |
| 13 | CPU entropy coding of W4 codes | ≥4.27 | CPU-bound | ≤+152 ceiling, ~+50 reachable | lossless | High | **Reject** |
| 14 | W3 model-wide | 3.53 | ~9–11 (11.3) | 3,158.1; +584.3 | Monad 0.782 [PC]; Falcon worse | Medium | **Reject** |
| 15 | Block float `bfp4_e3_g16/g32` | 4.12–4.22 | 4.6–5.0 [TICK] | 3,505–3,560; +165 to +220 | Monad 0.289 (2× int4) [PC] | Low | **Reject** |
| 16 | INT8 KV (Falcon) | KV 8 | native | ≤~+20 [PROJ] | Falcon free-run 87.1→57.8% [PC] | Low | **Reject now** |
| 17 | INT8 / int4+LRB/BDR Mamba state | state 8/4 | native | ≤+13–36 | Compounding risk [LIT] | Medium | Later, after drift probe |
| 18 | W2 / ternary + QAT self-distill | 2.28–2.53 | 6–10 (7.3–8.1) | 2,427.8–2,914.3; +828 to +1,315 | Monad PTQ 4.18/6.87, QAT 1.66/3.17 [PC] | Very high | **Reject** for this model size |
| 19 | RDP CI4 2D VQ at 2 bpw | 2.06 | 1.44 + RDP | 2,301.3; ≤+1,441 | Same as #18 risk | Very high | Reject unless #11 and QAT both change |
| 20 | Packed two-per-lane / cross-term dots | same | — | 0 | Separation fails with Q15 activations | High | **Do not build** |
| 21 | MPEG VMULQ/VMACQ/VRNDP/VRNDN | same | — | 0 | Emulator-documented only | Medium | **Do not build** |
| 22 | QuIP#/AQLM/QTIP codebooks; BITCOS; decode-late bins; KIVI 2-bit; KVQuant; ReadKV; FlagRot; KVarN | various | unpriced | 0 credited | Large-model literature only (see archived draft) | Very high | Parked |

## Kernel list for b-5fbif.6 (`rsp_weight_format_bench`, built by t64-numerics-kernels)

Priority order; each reports cyc/8 MAC on Falcon shapes (attention/MLP linears, `mamba_in_proj` 1,688×512, `mamba_out_proj` 512×768, head 32,768×512), exact match against the `rsp_numerics.py` oracle, and DMEM/DMA schedule. Budget column = PI-bound limit.

1. `w4_g32_hi_nibble_exact` — production contract (LPV byte, low nibble ×16 via VMUDN, calibrated headroom, exact ACC read); **first fix the errors=1 in the current W4 grouped/serial slabs.** Budget 14.5.
2. `w4c3_g32_cubic` — #1 plus u2/u3/A/B chain (VMULF, VMULF, VMULF, VMACF); levels must equal `_cubic(20040, 15104)` bit-for-bit. Budget 14.5.
3. `w8_g32_lpv` (head/embedding) plus `w8_lpv_row` control; head GEMV 32,768×512 separately timed. Budget 27.4.
4. `fwht_q15_{512,1024,2048}` with fused sign flips, in DMEM; report cycles per vector and rounding vs oracle.
5. `w6_g32_unpack` (3 bytes → 4 values) and `w3_g32_unpack` (3 bytes → 8 values) for the mixed allocation. Budgets 21.0 / 11.3.
6. `lowrank_r{8,16}_q15` side branch (two thin GEMVs) for equal-byte comparison against W6.
7. `attn_kv_q15_h64` score and value kernels (per-head scale), vs FP16-conversion control.
8. `mamba_conv1d_q15_4tap` and `mamba_ssm_state_q15` (state stays 16-bit), with 64-step drift vs FP16 oracle.
9. Controls already implemented: `paired_i4_centered_ref`, `legacy_i4_ref`, `i8_lpv_q15act`, `i4x2_packed_dot_cross_terms`.
10. One ternary control only if cheap: `ternary_group32_blocklane_vmadh` (Legend of Elya layout) to settle the RSP-bound question physically.

Do not build: packed cross-term variants beyond the control, MPEG-opcode kernels, decode-late bins, QTIP/AQLM reconstruction, BITCOS, CPU-dequant feeders. The RDP probe (`rdp_ci8_tlut_copy_probe`) belongs to b-5fbif.4.

## Formats and bit allocation for b-5fbif.7

**Formats to sweep on Falcon (N64-exact `n64_sweep.py`, GPTQ, `mac=exact`, `act=q15`, `hr=cal`):** `w4_g32` (baseline), `w4c3_g32` (new), `nf4_g32` (upper bound), `w4_g64`, `w3_g32`, `w6_g32`, `w8_g32`, `w8_lpv_row`; head variants W8 g32 vs W6 g32; ± Hadamard rotation once available. KV: `q15_h64`, `int8_h64`, K16/V8. Mamba state: Q15 (fixed).

**Allocation rule:** capacity ≤ 480.3 Mbit (60 MB). Start from P1 = head W8 g32 (143.1 Mbit) + everything else `w4c3_g32` (4.53) → 5.266 bpw mean, 4,172.7 ms/token [TICK-style]. Every upgrade must be paid for at equal bytes: 1M params W4→W6 = 2 Mbit = 2M params W4→W3 (q/o first) = 8M params g32→g64 = head W8→W6 on 1M head params. Rank moves by measured Falcon KL (and free-run agreement) gained per Mbit; stop when no move improves quality. ms/token stays ≈584.3 × mean bpw + 1,096.2 for every plan that respects each kernel's RSP budget.

**Starting candidates for the Falcon allocator (Monad-informed, to be confirmed):** P2 = P1 with q/o at W3 and v at W8; P3 = head W6 + v/down/out_proj W6; P4 = P1 + Hadamard. Falcon's own per-type sensitivity (lane t64-falcon-quant) decides.

## Consolidated console probes (deciding, in order)

1. W4 slab errors=1 fix + `w4c3_g32` cycles (b-5fbif.6).
2. Head W8 g32 GEMV cycles and full-token PI-bound check (b-5fbif.6).
3. `fwht_q15` cycles (b-5fbif.6), after host shows Falcon benefits.
4. `rdp_ci8_tlut_copy_probe` exactness and lookups/s under PI+SP (b-5fbif.4).
5. SP DMA re-anchoring of Tick from the physical rows (Tick owner; b-5fbif.5 evidence).

## Primary sources (selection; full list in lane SOURCES.tsv)

[SGI RSP Programmer's Guide](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf) (LPV/LUV, VU ops, DMA); [SGI RDP Command Summary](https://ultra64.ca/files/documentation/silicon-graphics/SGI_RDP_Command_Summary.pdf) and [N64 manual ch.12–13](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro13/13-08.html) (TLUT, copy/1-cycle); [VR4300 manual](https://n64dev.org/p/U10504EJ7V0UMJ1.pdf); [RDP-Timing-Tests](https://github.com/Thar0/RDP-Timing-Tests); [Legend of Elya N64](https://github.com/Scottcjn/legend-of-elya-n64); [QuaRot](https://arxiv.org/abs/2404.00456); [SpinQuant](https://arxiv.org/abs/2405.16406); [QLoRA/NF4](https://arxiv.org/abs/2305.14314); [any4](https://arxiv.org/abs/2507.04610); [GPTVQ](https://arxiv.org/abs/2402.15319); [SqueezeLLM](https://arxiv.org/abs/2306.07629); [LQER](https://arxiv.org/abs/2402.02446); [QuIP#](https://arxiv.org/abs/2402.04396); [AQLM](https://arxiv.org/abs/2401.06118); [QTIP](https://arxiv.org/abs/2406.11235); [ParetoQ](https://arxiv.org/abs/2502.02631); [Bitnet.cpp](https://aclanthology.org/2025.acl-long.457.pdf); [KIVI](https://arxiv.org/abs/2402.02750); [Quamba2](https://arxiv.org/abs/2503.22879).

Local evidence: [console quant microbench](2026-11-17_console_quant_microbench.md), [CPU data path probe](2026-11-17_cpu_data_path_probe_console.md), [Tick format pricing](2026-11-17_tick_quant_format_pricing.md), [Monad N64 quant analysis](2026-11-17_monad_n64_quant_analysis.md), [attention limits](2026-11-17_attention_context_limits.md); private results `Tensor64-Private/results/b-5fbif8-monad-n64-quant/`, `quant-sweep/g32/falcon/`, `t64-numerics-design/w4c3-monad/`.

## Appendix A0: Current 27-format inventory and corrected per-format Falcon Tick assumptions

**Generated from the checked-in 27 `Fmt(...)` declarations in `experiments/quant_sweep/rsp_numerics.py` and `tick_falcon.plan_cost` on this review, not from a new quant sweep.** Every row is the hypothetical *one-format Falcon body* + **tied W8 row head**, ctx64, FP16 KV; **not** all-uniform weights, not a resident build, not a physical timing measurement. Matrix bytes count group scales and row bases under Tick, not actual SD sector packing, head-slab rereads or image assets. The pricing model assumes overlapped PI/SP/RSP work; the quoted total adds Falcon Mamba **332.18 ms** and attention **431.80 ms** from SIM-TICK (both partial). CPU/SD service, full head-selection, buffers and context-dependent state are unpriced. An apparent improvement in a price row says **nothing** about Falcon quality.

| format ID | W8-row-head plan effective bpw | abstract matrix bytes | PI floor ms | partial SIM-TICK ms | kernel price provenance |
|---|---:|---:|---:|---:|---|
| `w16_row` | 14.5308 | 165,281,792 | 8,489.93 | 9,253.92 | extrapolated |
| `w8_lpv_row` | 8.0291 | 91,327,616 | 4,691.17 | 5,455.16 | extrapolated |
| `w8_luv_row` | 8.0291 | 91,327,616 | 4,691.17 | 5,455.16 | extrapolated |
| `w8_g32` | 8.4369 | 95,966,336 | 4,929.45 | 5,693.43 | analytic |
| `w6_g32` | 6.8056 | 77,411,456 | 3,976.35 | 4,740.33 | assumed |
| `w4_g32` | 5.1744 | 58,856,576 | 3,023.25 | 3,787.24 | extrapolated |
| `w4_g64` | 4.9705 | 56,537,216 | 2,904.11 | 3,668.10 | PHYS anchor only |
| `w4m_g32` | 5.1744 | 58,856,576 | 3,023.25 | 3,787.24 | extrapolated |
| `w4m_g64` | 4.9705 | 56,537,216 | 2,904.11 | 3,668.10 | PHYS anchor only |
| `w3m_g32` | 4.3588 | 49,579,136 | 2,546.70 | 3,310.69 | assumed |
| `w2om_g32` | 3.5431 | 40,301,696 | 2,070.15 | 2,834.14 | analytic |
| `w4o_g32` | 5.1744 | 58,856,576 | 3,023.25 | 3,787.24 | extrapolated |
| `w3_g32` | 4.3588 | 49,579,136 | 2,546.70 | 3,310.69 | assumed |
| `w3o_g32` | 4.3588 | 49,579,136 | 2,546.70 | 3,310.69 | assumed |
| `w2o_g32` | 3.5431 | 40,301,696 | 2,070.15 | 2,834.14 | analytic |
| `w2o_g16` | 3.9509 | 44,940,416 | 2,308.43 | 3,072.41 | analytic |
| `t_g32` | 3.5431 | 40,301,696 | 2,070.15 | 2,834.14 | analytic |
| `t_g64` | 3.3392 | 37,982,336 | 1,951.02 | 2,715.00 | analytic |
| `t_row` | 3.1353 | 35,662,976 | 1,831.88 | 2,595.86 | analytic |
| `nf4_g32` | 5.1744 | 58,856,576 | 3,023.25 | ≥3,787.24 | **decode unpriced** |
| `nf3_g32` | 4.3588 | 49,579,136 | 2,546.70 | ≥3,310.69 | **decode unpriced** |
| `w4c3_g32` | 5.1744 | 58,856,576 | 3,023.25 | ≥3,787.24 | **missing from Tick PRICE**; W4 g32 bytes only |
| `bfp4_e3_g16` | 4.9195 | 55,957,376 | 2,874.33 | 3,638.31 | assumed |
| `bfp4_e3_g32` | 4.8430 | 55,087,616 | 2,829.65 | 3,593.64 | assumed |
| `bfp3_e3_g16` | 4.1039 | 46,679,936 | 2,397.78 | 3,161.77 | assumed |
| `c4_g32` | 5.1744 | 58,856,576 | 3,023.25 | ≥3,787.24 | **decode unpriced** |
| `c4_g16` | 5.5822 | 63,495,296 | 3,261.52 | ≥4,025.51 | **decode unpriced** |

**Coverage result:** 27 exact IDs, 26 mapped in `tick_falcon.PRICE`, **`w4c3_g32` absent**. The `c4_g32`/`c4_g16` prices are incomplete because their RSP LUT decode is explicitly `None`; `nf4_g32`/`nf3_g32` are also incomplete even though Tick assigns a W16-equivalent RSP term, because the CPU/RDP codebook expansion path has not been physically validated. The **≥** symbol is a partial modeled floor and does not guarantee that a real implementation achieves the row's time. All other non-W4-anchor RSP rates are analytical/extrapolated/assumed; even the W4 anchor is not a per-format physical Falcon benchmark. This inventory covers the two companded C4 variants added after the historical 24-row table, plus `w4c3_g32`. If adding Tick support, add explicit decode rate and scale/packing ownership before claiming a complete price.

The original Appendix A below is retained **only as a historical 24-row experiment**: it uses **retired 65.6 MB/s SP DMA**, the obsolete fixed **1,096.2 ms** (attention/Mamba double count), and an **all-uniform** W4 head assumption. Its ms/token and “saved vs B0” values must not be compared to, or averaged with, the current Falcon W8-head table above.

## Appendix A (historical): legacy 24-format PI/SP estimates; superseded by A0

Saved column compares with checked-in `w4_g32_rsp` 3,725.4 ms. SP DMA uses Tick's 65.6 MB/s (see §0). NF4/NF3 rows assume CPU expansion; `w4c3_g32` equals the `w4_g32` row (4.53 bpw, PI-bound).

|format|effective bpw|RSP cycles/8 MAC|CPU cycles/8 MAC|PI ms|SP DMA ms|CPU ms|Mamba2 + attention ms fixed|Tick token ms|saved vs w4_g32_rsp ms|cycles label|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|`w16_row`|16.029|2.910|0.0|9365.3|2898.0|0.0|1096.2|10461.5|-6736.1|PROJECTED row-Q15; existing w16_q15 analog|
|`w8_lpv_row`|8.029|2.910|0.0|4691.2|1451.6|0.0|1096.2|5787.3|-2061.9|EXTRAPOLATED existing Falcon W8 LPV|
|`w8_luv_row`|8.029|2.910|0.0|4691.2|1451.6|0.0|1096.2|5787.3|-2061.9|PROJECTED LUV lane placement analog to LPV|
|`w8_g32`|8.529|3.785|0.0|4983.3|1542.0|0.0|1096.2|6079.5|-2354.1|PROJECTED row ledger + two group epilogues|
|`w6_g32`|6.529|6.072|0.0|3814.8|1180.4|0.0|1096.2|4910.9|-1185.5|ASSUMED 0.65 unpack + two epilogues|
|`w4_g32`|4.529|4.582|0.0|2646.2|818.8|0.0|1096.2|3742.4|-17.0|EXTRAPOLATED from physical W4 anchor + g32 epilogue|
|`w4_g64`|4.279|4.144|0.0|2500.2|773.6|0.0|1096.2|3596.3|+129.1|MEASURED-PHYS kernel anchor; Falcon Tick shape extrapolation|
|`w4m_g32`|4.529|4.582|0.0|2646.2|818.8|0.0|1096.2|3742.4|-17.0|EXTRAPOLATED same unpack cycles as W4 g32|
|`w4m_g64`|4.279|4.144|0.0|2500.2|773.6|0.0|1096.2|3596.3|+129.1|EXTRAPOLATED same unpack cycles as W4 g64|
|`w3m_g32`|3.529|5.672|0.0|2061.9|638.0|0.0|1096.2|3158.1|+567.3|ASSUMED 0.60 int3 + two epilogues|
|`w2om_g32`|2.529|6.755|0.0|1477.7|457.3|0.0|1096.2|2573.8|+1151.5|ANALYTIC frozen ternary2 + two epilogues|
|`w4o_g32`|4.529|4.582|0.0|2646.2|818.8|0.0|1096.2|3742.4|-17.0|EXTRAPOLATED same unpack cycles as W4 g32|
|`w3_g32`|3.529|5.672|0.0|2061.9|638.0|0.0|1096.2|3158.1|+567.3|ASSUMED 0.60 int3 + two epilogues|
|`w3o_g32`|3.529|5.672|0.0|2061.9|638.0|0.0|1096.2|3158.1|+567.3|ASSUMED same cycles as W3 g32|
|`w2o_g32`|2.529|6.755|0.0|1477.7|457.3|0.0|1096.2|2573.8|+1151.5|ANALYTIC frozen ternary2 + two epilogues|
|`w2o_g16`|3.029|7.630|0.0|1769.8|547.7|0.0|1096.2|2866.0|+859.4|ANALYTIC ternary2 + four epilogues|
|`t_g32`|2.529|6.755|0.0|1477.7|457.3|0.0|1096.2|2573.8|+1151.5|ANALYTIC ternary2 + two epilogues|
|`t_g64`|2.279|6.318|0.0|1331.6|412.1|0.0|1096.2|2427.8|+1297.6|ANALYTIC ternary2 + one epilogue|
|`t_row`|2.029|5.880|0.0|1185.5|366.9|0.0|1096.2|2281.7|+1443.7|ANALYTIC frozen ternary row|
|`nf4_g32`|4.530|2.920|157.8|2646.6|2892.8|19140.7|1096.2|20236.9|-16511.5|CPU Q15 expansion projected; RDP gather path unpriced|
|`nf3_g32`|3.529|2.920|150.1|2062.1|2892.8|18208.1|1096.2|19304.3|-15578.9|CPU Q15 expansion projected; RDP gather path unpriced|
|`bfp4_e3_g16`|4.217|5.016|0.0|2463.6|762.3|0.0|1096.2|3559.8|+165.6|ASSUMED W4 unpack + two pow2 epilogues/group|
|`bfp4_e3_g32`|4.123|4.582|0.0|2408.9|745.4|0.0|1096.2|3505.0|+220.4|ASSUMED W4 unpack + pow2 epilogue|
|`bfp3_e3_g16`|3.217|5.672|0.0|1879.4|581.5|0.0|1096.2|2975.5|+749.9|ASSUMED W3 unpack + two pow2 epilogues/group|

### Falcon Tick mapping follow-up (2026-11-18)

The 26/27 entry count in Appendix A0 is the review snapshot before this
follow-up. The Falcon planner and report now expose byte layouts for all
**27/27** registered formats on the same tied W8 row head. This is not
27 complete decode prices. The five partial rows are `w4c3_g32`,
`nf4_g32`, `nf3_g32`, `c4_g32`, and `c4_g16`. Cubic W4 uses its
declared packed g32 bytes (58,856,576 B including the tied head); its
in-lane decode has no price and does not inherit the different
compand kernel measurement. NF rows retain the extrapolated downstream
W16 GEMV term but mark their upstream expansion unpriced.

For mixed plans an unpriced stage no longer drops RSP work already
accounted for elsewhere. Overlap still reports only modeled terms; the
serial sum includes modeled SP DMA and is absent while a matrix decode
stage is unpriced. The existing selected W8 g32 overlap came out
unchanged at **5,693.43 ms/token** on the abstract plan; serialized
raw-SD Falcon remains a different, uncalibrated path. This does not
change the W8 format decision, hardware gates, or priorities.
