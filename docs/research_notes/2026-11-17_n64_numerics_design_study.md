# N64 numerics design study — final synthesis (Falcon-H1-Tiny-90M primary)

**Recommendation: retain Falcon-H1-Tiny-90M-Instruct with a W8 g32 GPTQ body and tied W8 row embedding/head as the quality reference.** The selected execution candidate streams from SD. The measured host reference uses FP16 KV and FP32 Mamba state; a lower-precision recurrence remains a separate experiment. The abstract **5,693.43 ms/token [SIM-TICK, partial]** is neither a measured W8 decoder time nor the price of the source-audited synchronous SD/scalar-CPU implementation. No resident low-bit allocation has demonstrated equivalent Falcon fidelity. [Owner decision and latest acceptance limits](2026-11-console-model-decision.md); [Falcon results](2026-11-18_falcon_n64_quant_analysis.md).

Prior final review, before the owner-selected continuation: **2026-11-18 09:24:52 PST**. Read TASK.md, GOAL/CURSOR/RESULT, the search/source inventory and relevant saved primary sources in `/Volumes/NVM/AI_Agent_Runtime/workspaces/platform-lead-outside/lanes/t64-numerics-design/`; reconcile lane final `18f6ab679`, actual round-71 reply/commit `4d5587e4`, all-format pricing follow-up `857684af3`, decision replay `a1a892089`, and newer full-prompt Ares receipt `b40aee0df`. Round 71 **landed** at `/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-t64-numerics-design-draft-20261118/reply.md`. Its outstanding claims are corrected below: all registered formats now have byte mappings; Falcon sensitivity and low-bit negative results exist; MPEG has limited physical evidence; fast kernels have restrictive fixtures; KV protocols differ. No new dispatch, console run, flash, model server or quality sweep was performed in this review.

The previous mixed historical/current text is preserved in [the pre-review archive](archive/2026-11-18_n64_numerics_design_study.pre-final-review.md); the earlier [pass-44 archive](archive/2026-11-17_n64_numerics_design_study.pass44-working-draft.md) retains the broader literature landscape. Their resident-W4 priorities, fixed overhead formula and old format coverage are historical, not active recommendations. The brief's original Monad-primary wording is superseded by the owner's Falcon decision on epic b-5fbif.

## Evidence labels and decision boundary

A label in a table caption/header governs all numerical cells in that table. Format names, issue/commit/source IDs and section numbers are identifiers.

| Label | What it establishes | What it does not establish |
|---|---|---|
| **[PHYS]** | Previously captured console observation for the stated ROM, input and boundary | A different kernel, Falcon layer or complete model |
| **[EMU]** | Emulator execution or emulator oracle | Silicon latency or complete silicon conformance |
| **[EMU/source]** | Inspected emulator implementation at a pinned revision | Emulator execution, silicon conformance or timing |
| **[PC]** | Saved host model/numerical evaluation with stated protocol | Factual-answer accuracy, silicon parity or another context/state protocol |
| **[SIM-TICK]** | Current timing-model output, with physical anchors and stated omissions | Physical latency, feasible overlap, or SD service |
| **[PROJ]** | Arithmetic, ideal layout, source-derived dimensions or proposed bound | A measurement; projected zero credit means no benefit has been admitted |
| **[LIT]** | Primary manual, official source or published paper | Direct Falcon/N64 validation unless the cited experiment actually used them |
| **[HOST-TEST]** | Bounded host regression/oracle test performed for this review | Model quality or device utilization |
| **[HOST-RECEIPT-VALIDATION]** | Independent checks of saved rows, tokens, aggregates or artifact pins | A second model evaluation, missing historical provenance or hardware execution |

### Current Falcon evidence

**[PC, ctx64]** The same held-out set contains **100** prompts, with **30** additional PC prompts. The retained Hessian is historically attributed to **64** calibration examples; see the [cache-lineage qualification](#continuation-matched-falcon-ctx64-candidate-evaluation) for missing original creation-time pins and the separate headroom calibration. Each scored window is recomputed from scratch with at most **63** preceding tokens, FP16 KV and FP32 recurrence. Generation metrics compare saved greedy token IDs to FP32 weights; they are fidelity metrics. The separate KV experiment in question 7 uses another reference protocol.

| Body / tied head | KL [PC] | Held-out generated-token match [PC] | Exact held-out / PC outputs [PC] |
|---|---:|---:|---:|
| W8 g32 GPTQ / W8 row | 0.001972 | 0.856695 | 65/100; 19/30 |
| W6 g32 GPTQ / W8 row | 0.024678 | 0.492750 | 12/100; 6/30 |
| Cubic W4 g32 GPTQ / W8 row | 0.225115 | 0.255044 | 0/100; 3/30 |
| NF4 g32 GPTQ / W8 row | 0.218914 | 0.256713 | 0/100; 2/30 |
| Tested nominal 4-bpw allocation | 9.922912 | 0.008391 | 0/100; 0/30 |

The [independent generation replay](../../experiments/quant_sweep/falcon_ctx64_generation_receipt.json) finds **55 W8-only versus 2 W6-only exact held-out outputs [PC]**; the tested mixed allocation differs on the first generated token for **all 130 prompts [PC]**. W6's slightly better bits-per-byte loss is therefore insufficient to replace W8. The [completed four-arm continuation](#continuation-matched-falcon-ctx64-candidate-evaluation) freshly repeats the W8/W6 controls and adds cubic/NF4 with independent receipt validation. Neither cubic nor NF4 approaches W8's reference fidelity on these cohorts; no task-answer correctness judgment or matched uniform-W4 comparison is claimed. Earlier Falcon BF16-storage/FP32-compute console parity is a different implementation, not evidence for this W8 path.

**Separate implementation evidence [EMU]:** corrected scalar W8 now matches its independent native C sampler on **32/32 IDs and 32/32 logits CRCs** both for the [cap-1 diagnostic](../../benchmarks/n64/falcon_w8/ares-parity.json) and [one complete bank prompt](../../benchmarks/n64/falcon_w8/ares-full-prompt-parity.json). The latter uses all **14 pretokenized IDs**, context **64**, ROM `d067a1a6` and bank `ecfc7e7a`; [RUN.md](../../benchmarks/n64/falcon_w8/RUN.md) records terminal success. This is TestFS/scalar-CPU parity, not raw SD, silicon, RSP speed, prompt encoding/display, or the Torch study's quality. Its **±2047 activation clamp and modulo-32-bit readout [PROJ/source contract]** differ from the Torch Q15/calibrated-headroom path. The old lane 957/artifacts remain held; the accepted receipts do not qualify them retroactively.

## 0. Current budget, provenance and transport

For the abstract unpadded matrices, **[SIM-TICK]**:
`token_ms = max(PI_ms, SP_DMA_ms, RSP_matrix_ms) + Mamba_ms + attention_ms + optional_transform_ms`.

| Current W8 g32 body / W8 row head quantity | Value | Provenance and limit |
|---|---:|---|
| Matrix bytes including scales/head | 95,966,336 B | [PROJ] Tick layout; not serialized SD sectors |
| Matrix MACs | 90,996,736 | [PROJ] shapes; head counted once |
| PI | 4,929.45 ms | [SIM-TICK] physical reference 2.4078 COUNT ticks/B; no SD latency |
| SP DMA | 283.16 ms | [SIM-TICK] physical idle 365.53 MB/s, PI slowdown 365.53/338.91 |
| RSP matrix work | 659.54 ms | [SIM-TICK] analytic/extrapolated grouped and row kernels |
| Mamba prep/scan/gate | 332.18 ms | [SIM-TICK] older INT16/RSP scan plus CPU prep/gate anchors, not the selected FP32-state implementation |
| Attention | 431.80 ms | [SIM-TICK] extrapolation, including 207.902613 ms reduction |
| Overlapped modeled token | 5,693.43 ms | [SIM-TICK] partial estimate |
| Serial sum of modeled terms | 6,636.13 ms | [SIM-TICK] **not an upper bound** on the real decoder |

Sources: [tick_falcon.py](../../experiments/quant_sweep/tick_falcon.py), [tick_plan_price.py](../../experiments/quant_sweep/tick_plan_price.py), [reconciled Falcon accounting](2026-11-18_falcon_n64_quant_analysis.md), [CPU/SP probe](2026-11-17_cpu_data_path_probe.md). Norms, residuals, embedding lookup, final selection and some state/conv work are unisolated. Do not re-add enclosing legacy head or MLP counters: they contain matrix work already priced here. Do not use the retired fixed attention-plus-Mamba overhead, which double-counted Mamba.

**[PROJ, source-audited serializer]** The [actual bank/source reconciliation](2026-11-18_falcon_w8_candidate_traffic.md) requests **103,199,232 sector B/token**: body **83,718,144**, head **18,890,752**, extra embedding slab **590,336**. It uses synchronous SD reads and scalar CPU GEMVs. At the historical PI rate those bytes convert to roughly **5.30 s [PROJ]**; that is not measured SD throughput or a lower bound on an unrelated service path.

**[PROJ, capacity]** A **60,000,000 B** matrix allowance differs from **64 MiB** cartridge SDRAM and **8 MiB** console RDRAM. Complete residency must include nonmatrix weights, tokenizer, buffers, stack and state. The [transport screen](../../codesign/rdram_placer/falcon_w8_transport_gate_receipt.json) still needs **82,608,128 external code B** under its optimistic resident-code assumptions, requiring **110.14 MB/s** to meet the owner's **750 ms** target. The W8 parity choice is not a claim of that speed.

**[PROJ, discovered discrepancy]** Current Tick omits the host `w16_row` FP16 row scales: **132,672 body rows × 2 B = 265,344 B**, adding **13.629766 ms** at the same PI reference. Retain current Tick **165,281,792 B / 9,253.92 ms** for reproducibility, and report metadata-corrected **165,547,136 B / 9,267.55 ms** separately. This is a documented pricing gap, not a code fix or physical result.

## 1. VR4300 data paths and CPU roles (b-5fbif.5)

**Mechanism and exactness.** Use cached, aligned loads for reusable activations and metadata; use Create Dirty Exclusive (CDE) for complete output lines when the producer owns them. CDE avoids a fill, but does not replace cache writeback before device reads or invalidation before device writes. Keep DMA ownership at cache-line granularity. The primary [Nintendo memory chapter, §§3.6.2–3.6.3](https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro03/03-06.htm) specifies an **8 KiB writeback cache, 16-byte lines and generally 8-byte DMA alignment [LIT]**. The [NEC VR4300 manual](https://n64dev.org/p/U10504EJ7V0UMJ1.pdf), CACHE operations, defines CDE; it does not promise a stream rate.

The corrected P3 medians from the [CPU probe](2026-11-17_cpu_data_path_probe.md), **3 repeats [PHYS]**, supersede the initial failed fixture. Rates are decimal MB/s; warm-cache loop bandwidth is not external RDRAM bandwidth.

| CPU path | Solo MB/s [PHYS] | +PI+SP MB/s [PHYS] | Decision |
|---|---:|---:|---|
| Cached warm LD | 269.66 | 269.66 | Reused data/metadata |
| Cached cold LD | 33.07 | 18.37 | Streaming cost matters |
| Cached line fill | 36.22 | 22.47 | Include misses |
| CDE + SD | 67.90 | 28.53 | Excludes final explicit writeback |
| CDE + SD + writeback | 40.19 | 20.88 | Appropriate producer-to-DMA boundary |
| Copy via CDE | 20.23 | 12.06 | Additional copy is not free |
| Uncached LD | 19.07 | 11.26 | Correctness/special I/O, not fastest bulk read |
| Uncached SD | 37.46 | 12.95 | Contention-sensitive |

Direct cart LW is **4.85 MB/s solo [PHYS]** but returns invalid data under competing PI. CPU DMEM accesses return invalid data during the tested SP-DMA conflicts. Those invalid timings are not usable rates. SP DMA's **365.53 MB/s idle [PHYS]** also falls under concurrent CPU RDRAM streams; do not assume separate engines imply independent memory bandwidth.

**Per-8 cost and bit budget.** CPU W4-to-Q15 expansion measured **3,547 COUNT ticks per 8×128 slab [PHYS]**, equivalent to **55.421875 CPU cycles per 8 weights / 0.075669 ms per slab [PROJ conversion]**, before a complete consumer schedule. The older **172 CPU cycles/8 MAC [PHYS]** anchor is scalar INT8 GEMV, not a measured Q15-attention rate. Bulk dequantization adds expanded RDRAM traffic and SP DMA; no competitive Falcon full-token CPU feeder is established. Cart code bits remain those in Appendix A, but expansion changes downstream bytes.

**Entropy option.** Monad W4 code entropy is **3.739 bits/code**, versus NF4 **3.963 [PC, lane pass-45 experiment]**. These are model-specific code entropies, not achievable Falcon stream sizes including scales and framing. Companding and lossless entropy coding are compatible; the available redundancy simply differs. Nintendo's [JPEG library](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro25/25-07.html) supplies a CPU-Huffman/RSP-transform precedent [LIT], not a Falcon-rate decoder.

**Decision and probe.** Keep CPU scheduling, cache ownership, activation/scalar tails and sampling. Credit **0 ms saved [PROJ]** for an unmeasured entropy/dequant feeder. The deciding CPU experiment is a host-validated, table-driven decoder with code/scale framing, followed by CPU cycles/code, cache ownership and end-to-end PI+SP contention counters on the console owner's schedule. Lossless exactness is achievable; decoder errors, underruns and contention are the risks. No per-format CPU cost should be invented from warm-cache bandwidth.

## 2. RDP as a coprocessor (b-5fbif.4)

**Mechanism.** CI8 could index a codebook whose output represents a pair of INT8 weights, or several smaller codes. CI4 could select a smaller codebook. Ideal index payloads are **4 bpw for CI8→2 weights, 2 bpw for CI8→4 weights or CI4→2 weights [PROJ]**, before codebooks, scales, padding and output conversion. This is a vector-quantization proposal, not the existing scalar GPTQ encoding.

The primary [Nintendo texture-memory chapter, §13.8](https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro13/13-08.htm) specifies **4 KiB TMEM**, with indexed texels in the lower half and replicated TLUT data in the upper half; CI8 addresses **256** entries, while CI4 selects among **16 palettes of 16 entries [LIT]**. The result passes through a texture/raster pipeline into a framebuffer, then needs RDRAM readback and SP DMA. TMEM is not directly available as CPU/RSP scratch.

**Cost/status.** [Nintendo RDP cycle modes](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro12/12-01.html) give copy-mode peak **4 pixels/clock**, versus **1 pixel/clock** for one-cycle mode [LIT]. Thus **8 scalar lookups need at least 2 copy clocks [PROJ peak arithmetic]**, excluding staging, memory, synchronization and the subsequent MAC. This is not an RDP cycles/8-MAC implementation cost. Combiner interpolation and blender framebuffer arithmetic impose color-format, rounding and clamp constraints; they are not an arbitrary signed dot product.

**Actual physical result:** the [TLUT probe](2026-11-17_console_quant_microbench.md#tlut-silicon-incomplete-and-inexact) ran. CI8/CI4 copy and one-cycle each returned zero output with **16,384/16,384 mismatches [PHYS]**; the combiner test did not complete. Status is **probe implementation failed; usable capability unresolved**. Failed-output byte rates are not decoding throughput. The manuals do not prove arbitrary palette words survive the chosen output format bit-exactly.

**Quality risk.** [GPTVQ](https://arxiv.org/abs/2402.15319) motivates vector codebooks; [any4](https://arxiv.org/abs/2507.04610) and [SqueezeLLM](https://arxiv.org/abs/2306.07629) motivate learned grids/outlier treatment [LIT]. None validates this Falcon/TLUT design, particularly at lower payload bits.

**Decision and probe.** Credit **0 ms saved [PROJ]** and leave b-5fbif.4 deferred. First repair output addressing, texture/tile/format setup, synchronization and teardown against an offline byte oracle. Only an exact result should proceed to owner-controlled physical measurement of RDP→RDRAM→DMEM traffic under PI+SP contention. Compare a host-trained Falcon codebook against uniform/cubic GPTQ at the same complete byte budget before investing in a production decoder.

## 3. LPV/LUV spare width and the accumulator (b-5fbif.6/.7)

**Load representation.** LPV produces signed byte values shifted into the high byte; LUV produces unsigned bytes shifted by **7 bits [LIT]**. They do not create two independent MAC lanes. The [SGI RSP Programmer's Guide, v1.1, packed-load narratives](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf) and [scalar references](../../experiments/quant_sweep/rsp_numerics.py) describe the representation; the continuation below documents conflicting multiply/VSAR pseudocode and pins the executable-source basis of the adopted contract. W8 LPV/LUV cost **1.426/1.427 RSP cycles per 8 MAC [PHYS, restricted slab]**; complete row/grouped Falcon costs remain the separate modeled values in Appendix A.

**Accumulator correction.** VMUDH/VMADH insert signed products shifted left **16 bits** into the **48-bit ACC [LIT narrative; EMU/source corroboration]**. This follows the SGI narrative and pinned Ares implementation, not the manual's conflicting width/truncation pseudocode. Reading HI:MD therefore exposes a signed **32-bit unshifted sum [PROJ from semantics]**. Two products of `(-32768)×(-32768)` already produce raw `2^47` and wrap to `-2^47`; the readout becomes **−2,147,483,648 [PROJ, exact integer calculation]**. A mathematically fitting unshifted Q15 dot does not prove this shifted chain fits. VMULF/VMACF has a different fractional/rounding contract and can use different headroom; it requires its own oracle. Decode instructions that overwrite ACC_LO must be accounted for.

**Local exactness evidence.** Monad W4 g32 GPTQ had KL **0.1419** for the exact calibrated contract, **1.3435** with the tested low-position saturated readout and **5.6718** without headroom [PC; [Monad study](2026-11-17_monad_n64_quant_analysis.md)]. That establishes sensitivity to a concrete contract, not that every Q15 implementation is exact. Preserve group-scale floors, signed extraction, saturation counts and partial-sum bounds on Falcon.

**Use the width for quality, conditionally.** The host Falcon wrapper rotates each linear input and its weight columns together; normalized block Hadamard preserves that linear algebra before quantization. Its older full-context W4 g64 KL improves **0.505713→0.175184**, while exact PC generations remain **1/30 [PC]**. This is not proof of a global rotation through nonlinear Mamba recurrence. Current Tick charges **2.14 ms [PROJ analytic floor]** for this transform, excluding shuffles, normalization and traffic. [QuaRot](https://arxiv.org/abs/2404.00456), [SpinQuant](https://arxiv.org/abs/2405.16406) and [SignRot](https://arxiv.org/abs/2611.16502) supply mechanisms and larger-model proxies [LIT], not free Falcon gains.

**Low-rank correction.** [LQER](https://arxiv.org/abs/2402.02446) motivates a residual branch [LIT]. For one **512×1,536** matrix, FP16 rank **8/16** adds **32,768/65,536 B** and **1.683/3.366 ms PI service [PROJ]**, plus two thin GEMVs and metadata. It is not zero-byte reconstruction. Compare it with W6 at equal total bytes; no Falcon low-rank acceptance result exists here.

**Actual W8 implementation boundary.** The [bank/readout audit](2026-11-18_falcon_w8_testfs_acceptance.md#numeric-preflight-do-not-substitute-the-earlier-q15-host-oracle) establishes that the native-C/TestFS parity control deliberately preserves a **±2047 clamp and modulo-32-bit shifted readout [PROJ/source]**. It finds sign-aligned head activation-box witnesses for wrap; this is not a measured activation-wrap rate. Do not silently widen arithmetic or lower the clamp in a layout-only change. Instrument pre-readout wide dots, shifted results and wrap counts, then requalify any improved numerical contract against the Torch quality reference.

**Decision and probe.** Keep calibrated activation precision and exact slice reconstruction; do not claim generic Q15 support from a low-amplitude fixture. The complete W8 group/row host oracle below passes signed-extreme and saved-weight-slab tests with synthetic inputs. Next compare a compiled RSP kernel against it, add real saved activation trajectories and complete head-row coverage, and account for all load, shuffle, epilogue and partial-sum instructions. For Hadamard and low-rank branches, require a ctx64 generation gain before implementation. No full-token speedup is credited from unused lane width alone: **0 ms [PROJ]**.

## 4. Small floats, block float and nonuniform codes (b-5fbif.6/.7)

**Separate the encodings.** The registered `bfp*_e3_*` formats use integer mantissas, packed group exponents and a row base. They are not native MXFP4/NVFP4. [OCP MX v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) and [NVIDIA NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) define different scale/element encodings [LIT]. RSP has no native floating-point multiply; an FP code must become an integer/fixed-point representation with an explicit conversion and scale path.

**Cubic route.** `rsp_numerics._cubic(20040,15104)` takes signed nibble `c=-8…7`, forms `u=c<<12`, then `u3=VMULF(VMULF(u,u),u)` and a fractional multiply/accumulate by the two coefficients. The generator requires **4 dependent VU operations per 8 decoded weights [PROJ instruction count]**, not a complete **4-cycle/8-MAC** kernel. Rounding, saturation, instruction hazards, ACC reuse and final MAC remain. `w4c3_g32` costs **4.531250 ideal bpw at K=512 [PROJ]** with group/row scales.

**[PC, Monad comparison only; receipt recovered]** The original cubic summary is now located at `/Volumes/NVM/Tensor64-Private/results/t64-numerics-design/w4c3-monad/summary.c3.json` (SHA-256 `e8356cae`). It records `w4c3_g32` KL **0.114882151708**, versus matched calibrated W4 g32 **0.141879043090** and NF4 g32 **0.100644531627**. These are original saved host measurements, corroborated by the raw run log; variant teacher-forced rows/logits were discarded, so this audit does **not** claim an independent KL recomputation. All retained generation metrics and the W4/NF4 symbol entropies were independently validated; see [the recovered receipt](#continuation-recovered-monad-cubic-receipt). The new matched Falcon study is tracked separately. Falcon `c4_g32` is a separate mu-law grid and the existing result is RTN: KL **0.394018**, **1/30** exact PC outputs [PC, older full-context protocol]. It does not validate cubic GPTQ.

| Route | Per-8-MAC status | Quality evidence and decision |
|---|---|---|
| In-lane cubic `w4c3_g32` | Unknown complete cost; current Tick marks decode unpriced | Matched Falcon KL 0.225115, 0/100 held-out and 3/30 PC exact [PC]; no whole-body promotion |
| NF4/NF3 LUT | CPU/RDP expansion or RSP select/gather work unpriced | NF4 matched Falcon KL 0.218914, 0/100 held-out and 2/30 PC exact [PC]; NF3 absent from this matched protocol. [QLoRA](https://arxiv.org/abs/2305.14314) remains method evidence [LIT] |
| Mu-law `c4_g16/g32` | Lookup unpriced | Existing Falcon RTN result is insufficient |
| Bench `w4_cmp` | **7.170 cyc/8 [PHYS]** | Map `s*(abs(s)+4)`, `s=code−8` [PROJ from source]; not cubic or mu-law |
| Bench `w4_bfp` | **4.140 cyc/8 [PHYS]** | Uses int16 power-of-two factors; not the packed host BFP map |
| Host BFP4-e3 g16 RTN | **5.019007 cyc/8 [SIM-TICK assumption, K512]** | Falcon KL **0.934108**, **0/30** exact [PC, full-context]; no adoption |
| Host BFP3-e3 g16 RTN | **5.675200 cyc/8 [SIM-TICK assumption, K512]** | Falcon KL **5.034838**, **0/30** exact [PC, full-context]; no adoption |
| Native-format FP4/FP8→Q15 | Unknown; separate encoder/converter required | No direct Falcon/RSP quality-cost result |

Power-of-two group scales trade representation fidelity for simpler scaling; the existing BFP/RTN versus uniform/GPTQ comparisons do not isolate that cause. FP8 may deserve a precision/range experiment, but the measured W8 reference already works, so no speed credit is justified from the format name.

**Decision and probe.** Build a complete integer level/scale oracle before timing a decode kernel. The matched cubic/NF4 arms below are complete against W8 and whole-body W6 with the same tied head and evaluation protocol; preserve the retained-cache/calibration qualification. A matched uniform-W4 control remains necessary to isolate an equal-byte nonuniform benefit. [any4](https://arxiv.org/abs/2507.04610) supports learned levels [LIT], but tensor-specific coefficients add metadata and need a new exact map. Current W4 g32 candidates share a **3,787.24 ms partial floor [SIM-TICK]** with **unknown** nonuniform decoding; no equal-byte speed gain is credited. Appendix A preserves all byte/cost distinctions.

## 5. W3, W2, ternary and training (b-5fbif.6/.7)

**Direct target evidence precedes proxy optimism.** These are saved Falcon results with the tied W8 row head, older full-context scoring and FP32 KV/state; they are not ctx64 reruns.

| Falcon body | KL [PC] | Exact PC outputs [PC] | Current disposition |
|---|---:|---:|---|
| W3 g32 GPTQ | 1.3982 | 0/30 | No whole-model adoption |
| W2-odd g16 GPTQ | 10.659954 | 0/30 | Failed PTQ candidate |
| Ternary g32 GPTQ | 6.566218 | 0/30 | Failed PTQ candidate |
| Ternary g64 GPTQ | 9.400226 | 0/30 | Failed PTQ candidate |

Sources: `Tensor64-Private/results/falcon-n64-quant/main/summary.A.json` and `summary.B.json`; [study/driver](2026-11-18_falcon_n64_quant_analysis.md). Monad's short **600-step QAT [PC comparison]** improved W2/ternary KL to **1.655/3.166**, still weak in that experiment; it is not a Falcon QAT trial.

**Packing mechanisms and exact costs.** Ordinary ternary formats currently store **2 code bits/weight [PROJ]**, not automatically the information-theoretic limit. Byte-crossing W3 unpack, W2 masks/shifts, and scalar-fed VCC/VMRG are distinct designs. The measured kernel-only costs are W3 VCC **6.952**, W2 XD **1.819**, centered ternary VCC **7.083**, and five-trit BAT **2.905 cycles/8 MAC [PHYS]**. Five-trit packing has **208 B/1,024 weights = 1.625 bpw [PROJ, actual bench slab]** before metadata and centering correction. Appendix B gives the restricted activation and unsigned-code contracts; these figures cannot replace grouped Falcon rates.

**Quality mechanisms worth preserving.** [GPTQ](https://arxiv.org/abs/2210.17323) uses reconstruction/second-order information; [AWQ](https://arxiv.org/abs/2306.00978) uses activation-aware channel scaling [LIT]. Keep RTN as a baseline and require a matched Falcon comparison before naming a winner beyond the measured GPTQ plan. Existing Falcon sensitivity already supports protecting Mamba out/down projections; the allocator section states its limits.

[QuIP#](https://arxiv.org/abs/2402.04396), [AQLM](https://arxiv.org/abs/2401.06118) and [QTIP](https://arxiv.org/abs/2406.11235) add rotations/lattice, additive-codebook and trellis candidates [LIT]. Their lookup/state/coefficient traffic and N64 unpack costs remain unpriced. [BitNet b1.58](https://arxiv.org/abs/2402.17764) and [bitnet.cpp](https://aclanthology.org/2025.acl-long.457.pdf) do not prove that a pretrained Falcon can be replaced by a ternary model without substantial training.

**Small-model literature prevents a blanket impossibility claim.** [ParetoQ v2, Figs.2–3](https://arxiv.org/html/2502.02631v2) includes MobileLLM-**125M**, with a **100B-token** scheduling experiment and reported fine-tuning saturation near **10B tokens for W3/W4**, versus **30B for lower-bit regimes [LIT, proxy]**. These are study budgets, not a proposed spend here. [Quamba2 v4, Table 10](https://arxiv.org/html/2503.22879v4) reports **130M** Mamba LAMBADA accuracy **43.7% FP16, 37.6% W4A8 blocks, 37.0% with W4 head and 33.4% with W4 embedding/both [LIT, proxy]**. This supports head/embedding caution without transferring the percentages to Falcon-H1.

**Decision and probe.** Defer whole-model sub-W4 deployment; it has not qualified. Public calibration/QAT corpora and teacher-generated data are possible routes even without Falcon's original pretraining corpus. Test selected-projection W6 reductions and selected low-bit projections on the known Falcon reference; authorize longer QAT only as a separate experiment with a justified budget. Sparse/bitmap and outlier-row approaches must report actual nonzeros, indices, row-base traffic and adversarial decode tests. Current whole-model W3/W2/ternary timing numbers in Appendix A are conditional models with failed or absent quality, not achievable accepted speedups.

## 6. Packed dots, MPEG opcodes and instruction limits (b-5fbif.6)

**Packed products.** Packing several values into a lane can share masks/loads, but a lane still performs one product. Multiplying packed fields introduces cross terms; extraction requires signed bounds and guard bits. The new cross-DMEM/folding kernels are useful measured constructions, not evidence of independent full-range Q15 subword products. Keep the existing packed-dot control; do not schedule a new production packed pipeline without a complete signed oracle and a better end-to-end budget.

**Instruction inventory.** The [SGI guide, pp.39–43 and instruction definitions](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf) defines in-order SU/VU pairing [LIT]. Vector loads/stores/moves consume SU issue; scalar flag feeding therefore competes with the loads it accompanies. Computational VU results need **3 intervening cycles [LIT]**. Data-memory and instruction footprints must each fit **4 KiB [LIT]**, including lookup tables, DMA buffers, constants and code.

| Facility | Useful role | Required boundary |
|---|---|---|
| LPV/LUV/LQV/LRV/LDV and stores | Packed load, lane alignment and output | Signed interpretation, wrap/alignment and SU slots |
| VMUDH/VMADH; VMUDL/M/N and variants | Integer/partial-product accumulation | Shift, signedness, ACC slices, group headroom |
| VMULF/VMACF | Fractional products, polynomial/scale chains | First rounding, clamp and dependency timing |
| VAND/VOR/VXOR; compare + VMRG | Masks, signs, ternary selection | ACC/flag side effects; no assumed free decode |
| CTC2/CFC2 and scalar loads | VCC/VCO/VCE transfer | SU contention and transfer hazards |
| VADD/VSUB/VADDC, element selectors | Butterflies and carry handling | Saturation/carry state and shuffles |
| VSAR | Separate ACC slices | Correct signed reconstruction and extraction timing |
| VRCP/VRSQ | Reciprocal/normalization approximations | Precision, dependent scheduling and reference checks |

**ACC side effect:** `VAND`/`VMRG` write ACC_LO; the measured low-bit kernels deliberately accumulate above that portion. Changing to a low-anchored long accumulation without rescheduling can destroy live sums. This is explicit in [bench source](../../benchmarks/n64/rsp_weight_format_bench/main.c), `acc0_shift` and `xsrc`, not merely a theoretical hazard.

**MPEG correction.** VMULQ/VMACQ/VRNDP/VRNDN are no longer emulator-only evidence in this corpus: **6/6 supplied cases matched the Ares oracle [PHYS]**, at **1.061 RSP cycles/op [PHYS]** versus **1.062 [EMU]**, including the supplied selector variants. This is limited conformance, not an exhaustive test, and cycles/op is not cycles/8 MAC of an ML kernel. No candidate shows a useful Falcon acceleration from these opcodes.

**Decision and probe.** Credit **0 ms saved [PROJ]** for packed/MPEG/bitwise or decode-late/add-before-multiply proposals absent a benefiting complete kernel. Preserve opcode cases as regression controls. A new kernel must enumerate SU/VU issue, load hazards, ACC/flag clobbers and live DMEM, then compare full arithmetic to a wide host oracle. The [G3 frontier](../../codesign/rsp_superopt/search/frontier.md) and [format decisions](../../codesign/binding_chain_750/lever5/FORMAT_DECISIONS.md) demonstrate why emulator body-cycle gains and whole-token physical gains must remain separate.

## 7. KV formats and Falcon recurrent-state accounting (b-5fbif.7)

**Keep the protocols distinct.** The [KV agreement experiment](../../benchmarks/n64/kv_agreement/run_kv_agreement.py) compares against FP32 KV with **full context**, trims attention KV for the windowed runs, and leaves Mamba state running. It used **24 prompts and 32 generated tokens [PC]**. Its percentages are not the scratch-recomputed ctx64 protocol used to choose W8.

| Falcon windowed KV | Free-run token agreement [PC] | Teacher-forced top-1 agreement [PC] | Interpretation |
|---|---:|---:|---|
| FP32-window / FP16 | 87.11% | 94.53% | Window/reference difference already present |
| INT8 | 57.81% | 92.58% | Additional free-run damage |
| Unscaled raw Q15 | 1.30% | 51.82% | Wrong numerical range; not scaled-Q15 evidence |

A separate older W8/full-context ablation gives INT8-KV KL **0.006864 / 16 of 30 exact outputs**, versus W8 control **0.001973 / 19 of 30 [PC]**. Both protocols argue against default INT8 KV; neither proves per-head-scaled Q15 is unsafe or safe. Monad's scaled-Q15 and INT8 successes remain comparison evidence only.

**Cart bits versus state bytes.** KV/state precision does not reduce weight-cart bpw. Falcon has **6,144 KV elements per token; ctx64 FP16 occupies 0.75 MiB [PROJ from geometry]**. Current attention pricing scales only the reduction term by bytes, with quantization/dequantization and changed arithmetic unpriced.

| KV representation | B/element [PROJ] | Attention ms [SIM-TICK] | W8 partial ms/token [SIM-TICK] | Model saving vs FP16 [SIM-TICK] |
|---|---:|---:|---:|---:|
| FP16 / raw Q15 | 2.000000 | 431.80 | 5,693.43 | 0 |
| `q15_h64` | 2.031250 | 435.05 | 5,696.68 | −3.25 |
| `int8_h64` | 1.031250 | 331.10 | 5,592.73 | 100.70 |
| `int8_pow2` | 1.015625 | 329.48 | 5,591.10 | 102.33 |
| `int6_h64` | 0.781250 | 305.11 | 5,566.74 | 126.69 |
| `int4_h64` | 0.531250 | 279.12 | 5,540.75 | 152.68 |
| `int4_g16` | 0.625000 | 288.87 | 5,550.50 | 142.93 |
| `k8v4` / `k4v8` | 0.781250 | 305.11 | 5,566.74 | 126.69 |

These are ceilings on the saving from the modeled byte-reduction term, not measured gains. K16/V8 is not registered: **1.531250 B/element / 48.727175 ms saving [PROJ]** if both halves carry per-head FP16 scales, or **1.515625 / 50.351414 [PROJ]** if K16 is raw and only V8 is scaled. Specify the layout before pricing it. The older “at most about 20 ms” Falcon saving is retired.

[KIVI](https://arxiv.org/abs/2402.02750) uses asymmetric key/value axes; [KVQuant](https://arxiv.org/abs/2401.18079) adds pre-RoPE/nonuniform/outlier choices [LIT]. Their named Falcon models are not this Falcon-H1-Tiny hybrid. ReadKV, KVarN, FlagRot, rotated residuals and progressive reads remain corpus candidates with no qualified Falcon gain or N64 decoding schedule. Each needs an explicit metadata and query/read/reconstruction cost.

### Mamba2 is not one GEMV

All dimensions/memory below are **[PROJ, official config saved as lane sources/S166.json plus checked-in geometry]**. There are **24 hybrid blocks**. Mamba state has **1,179,648 elements**, requiring **4.5 MiB FP32** or **2.25 MiB at 16 bits**, independently of the attention window.

| Operation | Numerical/shape boundary [PROJ] | Required precision and timing receipt |
|---|---|---|
| `in_proj` | 1,688×512 GEMV | W8 g32 reference; protect gate/B/C/dt channels, calibrate separately |
| `conv1d` | Four-tap depthwise update plus carried history and activation | Independent convolution/history oracle; include state moves and nonlinearity |
| A/D/dt and selective state update | Exponential/discretization, B/C coupling, state read/write | FP32 reference; separately test scale/rounding, recurrence drift and gating |
| Output gate / residual processing | Elementwise nonlinear/normalization work | Do not hide it in a matrix MAC constant |
| `out_proj` | 512×768 GEMV | Most sensitive measured matrix type; preserve W8 until better evidence |

The older combined `w4_state8` ablation (W4 body, q8 conv, s8 recurrence and FP16 auxiliaries) has KL **0.505946** versus W4 control **0.505713**, with **1/30** exact PC outputs for both [PC, full-context]. This is weak combined evidence; it isolates neither convolution nor recurrence and does not validate the selected W8 ctx64 path.

[Quamba2 v4, §4 and Appendix E](https://arxiv.org/html/2503.22879v4) supplies channel reordering, B/C grouping and calibrated cached-state quantization mechanisms [LIT, other Mamba models]. Low-rank bypass/directional rounding are additional corpus hypotheses, not approved state replacements.

**Decision and probe.** Retain FP16 KV and FP32 state as the host quality control. Test scaled Q15 KV against that control, then convolution and recurrence independently over matched trajectories; record saturation, state error, logits and free-run divergence, including window resets. The historical **332.18 ms [SIM-TICK]** aggregate is not decomposed enough to give exact per-8-operation costs or a low-bit state saving. No such cost is invented. A passing isolated format still needs a complete RDRAM/DMEM layout and physically timed update before deployment.

## Ranked decisions: quality first, then complete byte and timing evidence

All main-plan prices use the same tied W8 row head and ctx64 FP16 KV. **[SIM-TICK]** savings compare with the selected **5,693.43 ms** partial model; they are not physical gains. “Unknown / 0 credit” means a complete implementation has not earned a speed claim. Effort is engineering judgment.

| Priority | Candidate | Partial price / saving [SIM-TICK unless stated] | Quality risk / evidence | Effort and decision |
|---:|---|---|---|---|
| 1 | W8 g32 body / W8 row head | 5,693.43 ms / baseline | Best measured ctx64 fidelity [PC] | Medium-high; retain reference, complete implementation |
| 2 | Targeted W6 from W8, attention first | Exact template prices below; quality unknown | Falcon sensitivity supports order, not joint acceptance | Medium; next bounded host experiment |
| 3 | Whole W6 g32 body / W8 row | 4,740.33 ms / 953.10 ms | 12/100 exact held-out versus W8 65/100 [PC] | Low additional format work; measured compromise, not default |
| 4 | Per-linear Hadamard + W4 g64 | 3,670.24 ms / 2,023.19 ms; transform floor only | Older KL improves; only 1/30 exact [PC] | Medium; matched ctx64/transform-cost experiment |
| 5 | Cubic/NF4 GPTQ at W4 g32 bytes | ≥3,787.24 ms / ≤1,906.19 ms | Both 0/100 held-out exact; 3/30 cubic and 2/30 NF4 PC exact [PC] | Medium-high; no whole-body promotion; uniform-W4 control and complete decode unpriced |
| 6 | Mixed W4/W6/W8 or sparse outlier rows | Plan-specific, unknown accepted price | Tested low-byte allocation failed; outlier-row KL gain small [PC] | Medium-high; measure joint free-run, no additive KL assumption |
| 7 | Scaled Q15 KV | 5,696.68 ms / −3.25 ms before arithmetic changes | Falcon untested; Monad comparison only | Medium; correctness/range experiment |
| 8 | K16/V8 or INT8 KV | K16/V8 ≈48.73–50.35 ms saving [PROJ]; INT8_h64 100.70 ms modeled | Existing INT8 free-run damage [PC] | Medium; keep FP16, conditional asymmetric probe |
| 9 | W4 + low-rank repair / learned VQ | Complete price unknown; residual/codebook bytes added | Larger-model proxies [LIT] | High; compare with equal-byte W6, no speed credit |
| 10 | Mu-law C4 RTN / BFP4 | C4 ≥3,787.24; BFP4 g16 3,638.31 ms | Full-context KL 0.394018 / 0.934108 [PC] | Medium; controls, not selected |
| 11 | Whole W3 | 3,310.69 ms / 2,382.74 ms | Failed Falcon generations [PC] | Medium; no whole-model deployment |
| 12 | Whole W2/ternary | W2 g16 3,072.41; ternary g32 2,834.14 ms | Direct Falcon PTQ failure; extended QAT unproven | High; research only |
| 13 | Lower-bit Mamba conv/state | Unpriced component changes / 0 credit [PROJ] | Only combined older ablation; recurrent drift risk | High; isolate first |
| 14 | RDP TLUT codebooks | Unpriced / 0 credit [PROJ] | Physical readback failed; Falcon VQ untested | Very high; offline probe repair only |
| 15 | CPU entropy/dequant feeder | Unpriced full schedule / 0 credit [PROJ] | Lossless coding possible; Falcon entropy unknown | High; defer until measured benefit |
| 16 | Native FP4/FP8, QuIP#/AQLM/QTIP, decode-late, BITCOS | Unpriced / 0 credit [PROJ] | Proxy quality and missing N64 kernels | High; preserve hypotheses, do not adopt |
| 17 | More packed dots / MPEG-specific pipeline | No benefiting full kernel / 0 credit [PROJ] | Limited fixture/opcode evidence only | High; retain controls |

**Unresolved, explicitly:** a compiled RSP W8 group/head kernel matched to the completed host oracle; unrestricted activation and ACC bounds; exact serialized layout and tied-head/embedding traffic; SD command/transfer and scalar-CPU service; standalone conv/state/nonmatrix costs; matched ctx64 uniform-W4/rotation/W6-mixed quality and missing historical cache provenance; scaled-Q15 KV; correct TLUT output. A passing small host test, physical slab or byte-fit result cannot close the other categories.

## Historical comparison retained without active adoption claims

The archived resident-W4 ranking remains available in the [pre-review snapshot](archive/2026-11-18_n64_numerics_design_study.pre-final-review.md) and [pass-44 working draft](archive/2026-11-17_n64_numerics_design_study.pass44-working-draft.md). It used different head/scales, retired SP timing and an obsolete attention/Mamba overhead. Its “adopt cubic,” “adopt Q15 KV,” universal PI-bound slack, and Monad-derived q/o allocation are not Falcon decisions. This final note keeps the underlying Monad experiments as comparisons and uses the current source-generated table below for every registered Falcon format.

## Kernel list for b-5fbif.6

### Appendix B: exact measured per-8-MAC status

All rows below are **[PHYS, isolated 8×128 slab, ROM c1c8642c]** from [the console microbench](2026-11-17_console_quant_microbench.md), with capture `/Volumes/NVM/Tensor64-Private/results/rsp_lowbit_formats/sc64_20261118T0512Z/capture.log`. Exact means equality to that fixture's integer oracle. CPU table construction, input staging, general group-scale handling and full-token scheduling are outside the quoted kernel time.

| Variant | Physical RSP cycles/8 MAC | Fixture exact? | Transfer limit |
|---|---:|---|---|
| `w16` | 1.427 | Yes | Low-amplitude synthetic input, not full-Q15 proof |
| `w8_lpv` | 1.426 | Yes | Does not validate Falcon g32 epilogue or full head |
| `w8_luv` | 1.427 | Yes | Unsigned-load/zero-point contract required |
| `w4_serial` | 4.912 | No | Reject as implementation evidence |
| `w4_grouped` | 2.788 | No | Reject as implementation evidence |
| `w4_swpipe` | 3.076 | No | Reject as implementation evidence |
| `w4_dualfill` | 3.289 | No | Reject as implementation evidence |
| `w4_bat` | 3.171 | Yes | Unsigned codes; bounded fixture; group scales unvalidated |
| `w4_xd` | 1.583 | Yes | Unsigned codes; CPU-folded activations |
| `w2_xd` | 1.819 | Yes | Unsigned codes; CPU-folded activations |
| `w3_vcc` | 6.952 | Yes | Folded activation and flag-feeding contract |
| `t_vcc` | 7.083 | Yes | Centered ternary fixture only |
| `t5_bat` | 2.905 | Yes | Raw trits 0/1/2; centered correction missing |
| `w4_cmp` | 7.170 | Yes | Bench polynomial, not `w4c3_g32` |
| `w4_bfp` | 4.140 | Yes | Bench factors, not packed `bfp*_e3_*` |

**Source-derived limits [PROJ]:** `main.c:init_fixture/xsrc/acc0_shift` uses activations in **[-256,255]**. Conservative symmetric bounds preventing only signed-int16 **fold** overflow are **|x|≤1,927 for W4 XD**, **409 for W2 XD/W3 VCC**, and **8,191 for five-trit BAT**. Separate accumulator headroom is still needed. The shifted accumulator contracts use **11 bits for W4 XD**, **13 for W2 XD/W3 VCC**. Centering raw ternary requires the applicable `sum(x)` correction. See [main.c](../../benchmarks/n64/rsp_weight_format_bench/main.c), [lowbit_table.py](../../benchmarks/n64/rsp_weight_format_bench/lowbit_table.py) and [bounded host algebra test](../../benchmarks/n64/rsp_weight_format_bench/test_lowbit.py).

No whole-console RSP/CPU/PI utilization was measured in this review. A microkernel's cycles divided by a PI issue budget is a **projected budget fraction**, not utilization. The old W4 issue-budget ratio is intentionally not used as an acceptance metric.

### Concrete implementation order and deciding probes

1. **`w8_g32_lpv_body` + `w8_lpv_row_head`.** Match the selected GPTQ/scale-floor contract, signed codes and row/group epilogues. Cover attention/MLP, `in_proj 1688×512`, `out_proj 512×768` and the full tied `head 32768×512` [PROJ geometry]. Distinguish the row-scaled head from group-scaled body. Report exactness, saturation, setup, DMA and cycles separately; include complete **4 KiB DMEM/4 KiB IMEM [LIT limits]** accounting.
2. **Activation-fold/ACC adversarial controls.** Explicitly test full signed range, two-product VMUDH overflow, ACC_LO clobber, asymmetric codes/zero points and accumulated group-scale rounding. Retain the fast XD/BAT/VCC fixtures as controls; redesign or constrain the production contract before transferring their costs.
3. **`w6_g32_unpack`**, then selected `w3_g32_unpack`. Specify the byte layout and padding, signed unpack, scale ownership and final partial group. Test only after the corresponding Falcon per-projection precision change is useful.
4. **`w4c3_g32_cubic`** with exact integer levels from `_cubic(20040,15104)`. Count all dependent polynomial operations and the following MAC; do not substitute `w4_cmp` timing. Keep uniform W4 and NF4 as matched quality controls; all codebook metadata counts.
5. **`fwht_q15` and optional low-rank residual branch.** Match the actual block sizes used by the host's linear transform, including padding, signs, loads/shuffles, normalization and rounding. Price cycles/vector for transforms and both GEMVs for low-rank; “cycles/8 MAC” alone is not meaningful.
6. **`attn_kv_q15_h64`** score/value kernels versus FP16 conversion, plus an explicitly specified K16/V8 experiment. Record per-vector scales and complete QK/PV cost; no Falcon Q15 adoption yet.
7. **Separate Mamba kernels:** depthwise convolution/history, A/D/dt preparation, state update, gating and out projection. First match saved FP32 trajectories, then test narrower storage/arithmetic independently. Do not reuse weight-GEMV pricing for state operations.
8. Keep the existing packed-dot and supplied MPEG cases as controls. Defer additional MPEG, arbitrary packed cross-term, decode-late, BITCOS and trellis pipelines until a costed exact candidate exists. RDP repair remains b-5fbif.4.

Physical validation belongs to the console owner. Preserve the original held lane 957 and old artifacts. The newer cap-1 and full-prompt scalar TestFS receipts above are already accepted; do not rerun them or mistake them for physical SD/RSP validation.

## Formats and bit allocation for b-5fbif.7

**F0 — retained control:** body `w8_g32` GPTQ, head/embedding `w8_lpv_row`, FP16 KV, FP32 recurrence. Preserve head tying, calibration source, prompt keys/token IDs, scale floor, saturation and packer receipts. The required scale floor is **2^-14 before FP16 cast [PROJ/source contract; host regression tested]**; the former near-zero-scale NaN is not evidence against INT8 precision itself.

**F1 — bounded reductions from F0:** one matrix type at W6 across the same layers, then selected layer-specific changes. The existing sensitivity study used **16 teacher-forced items, dequantized GPTQ FP32 `mac=float`, all 24 layers per type [PC]**. It is not N64-exact arithmetic, not a ctx64 joint-generation test, and its deltas cannot be summed into a quality prediction. Protect Mamba out projection and FFN down projection; attention is the first reduction experiment.

The following table joins **observed W4/W3 delta KL [PC]** with **hypothetical W6-only allocation bytes/prices [PROJ/SIM-TICK]**. Each W6 template retains W8 everywhere else and the W8 row head. **W6 quality for these individual templates is unknown.**

| Type changed to W6 | Observed W4 ΔKL [PC] | Observed W3 ΔKL [PC] | W6 template matrix B [PROJ] | Partial ms/token [SIM-TICK] | Modeled saving ms [SIM-TICK] |
|---|---:|---:|---:|---:|---:|
| `q_proj` | 0.004957 | 0.018060 | 94,393,472 | 5,612.64 | 80.79 |
| `k_proj` | 0.005316 | 0.017224 | 95,573,120 | 5,673.23 | 20.20 |
| `v_proj` | 0.010068 | 0.035134 | 95,573,120 | 5,673.23 | 20.20 |
| `o_proj` | 0.004867 | 0.021303 | 94,393,472 | 5,612.64 | 80.79 |
| `in_proj` | 0.029155 | 0.103058 | 90,780,800 | 5,427.07 | 266.36 |
| `out_proj` | 0.193738 | 0.394465 | 93,607,040 | 5,572.24 | 121.19 |
| `gate_proj` | 0.016283 | 0.052219 | 93,607,040 | 5,572.24 | 121.19 |
| `up_proj` | 0.035786 | 0.119147 | 93,607,040 | 5,572.24 | 121.19 |
| `down_proj` | 0.098411 | 0.283960 | 93,607,040 | 5,572.24 | 121.19 |

Sensitivity files: `Tensor64-Private/results/falcon-n64-quant/main/sens.w4_g64.on.w8_g32.json` and `sens.w3_g32.on.w8_g32.json`; implementation `falcon_n64.py:sensitivity`. The observed sparse `ol=8` W8-row rescue on the W4 body gives KL **0.497651** versus **0.505713**, with **1/30** exact for both [PC, older protocol]; it does not establish a useful sparse allocation.

**F2 — equal-byte low-bit quality comparison:** retain uniform `w4_g32` GPTQ, cubic `w4c3_g32` GPTQ and `nf4_g32` GPTQ with the same F0 head/KV/state and documented calibration artifacts. Cubic/NF4 are now evaluated against F0 and whole-body W6 below; neither replaces F0 on measured reference fidelity. The matched uniform-W4 arm remains open. Teacher forcing uses scratch-recomputed ctx64; generation uses bounded cached trajectories as specified below. Retain C4/RTN and BFP as separate controls, not aliases. Re-evaluate the existing per-linear Hadamard candidate in this same protocol.

**F3 — residency research:** evaluate a complete serialized W4/W6/W8 plan only after measured joint quality. Ideal same-group W8→W6 saves **2 bits/weight [PROJ]**; actual metadata, alignment, table and embedding/head traffic must still be counted. Even all-W6 body plus W8 head is **77,411,456 B [PROJ]**, above the provisional **60,000,000 B** allowance. Whole W4 g64 body is **56,537,216 B [PROJ]** before nonmatrix assets but fails current quality. The tested nominal 4-bpw mix is a negative result; the old 3-bpw request is infeasible within its tested W2-g16/W8-head grid. Do not silently lower the head or import Monad q/o choices to force capacity.

**F4 — orthogonal storage experiments:** scaled Q15 KV, precisely encoded K16/V8, convolution history, then recurrent state, one change at a time before combination. Use high-precision controls and long enough trajectories to expose accumulated error. Whole-model W2/ternary QAT, low-rank/VQ/trellis and native FP alternatives remain conditional research.

**Selection rule:** compare fidelity/answer quality and complete bytes independently, then rank matching implementations by measured token time or a stated partial simulation. Require a real packer/layout and correctly timed arithmetic before replacing F0. None of the bit-allocation templates is a new owner format decision.

## Consolidated probe decisions and integration status

| Area | Decision now | Deciding evidence still required |
|---|---|---|
| CPU paths, b-5fbif.5 | Adopt corrected P3 rates and cache ownership; keep closed evidence distinct from new work | Falcon feeder only if actual decode cycles and contention justify it |
| RDP, b-5fbif.4 | Keep deferred; failed readback gets no throughput credit | Offline exact output/teardown, then owner-controlled contention measurement |
| RSP, b-5fbif.6 | Preserve exact fixture controls and completed W8 host oracle; reject inexact W4 kernels | Compiled W8 body/head scaling and layout schedule, parity against the oracle and physical timing |
| Formats, b-5fbif.7 | Retain W8 after completed W8/W6/cubic/NF4 matched host comparison; preserve all-format inventory | Targeted W6, matched uniform-W4/rotation, actual packed bytes, recurrence/KV isolation |
| Tick | Use current model and explicit unpriced stages | W16 scale-byte correction; matched grouped-kernel anchors; separate conv/state and SD service |

**Required integrations:** attach the final commit and these adoption deltas to b-5fbif.4/.5/.6/.7 and mail tensor64-lead. Do not reopen/close another actor's completed work merely to attach an audit; comments distinguish accepted evidence from future implementation. Round 71's substantive gaps are integrated; no missing reply is claimed.

**Single next step:** evaluate a host-only, matched-ctx64 **targeted W6 attention-projection allocation** from F0, preserving the tied W8 row head and recording generation fidelity, saturation and complete serialized bytes. The completed whole-body W6/cubic/NF4 run is not that selected-projection experiment. The existing broad type sensitivity supplies the order; do not rerun it as if absent. A uniform-W4 control and matched rotation remain separate comparisons. Console/SD validation is subsequent work under its existing owner.

## Primary sources and local evidence trail

The lane corpus remains the long-form bibliography; source numbers are not assumed to equal TSV row positions. Use the primary URLs and exact local artifacts named beside each claim.

- **N64 architecture:** NEC [VR4300 User's Manual](https://n64dev.org/p/U10504EJ7V0UMJ1.pdf), CACHE and memory chapters; SGI [RSP Programmer's Guide v1.1](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf), issue/loads/ACC/instruction pages; Nintendo [memory §3.6](https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro03/03-06.htm), [RDP modes §12.1](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro12/12-01.html) and [TMEM §13.8](https://ultra64.ca/files/documentation/online-manuals/man-v5-1/pro-man/pro13/13-08.htm).
- **Target source and measurements:** [owner decision](2026-11-console-model-decision.md), [Falcon quant study](2026-11-18_falcon_n64_quant_analysis.md), [saved-generation replay](../../experiments/quant_sweep/falcon_ctx64_generation_receipt.json), [CPU probe](2026-11-17_cpu_data_path_probe.md), [physical kernel/TLUT capture index](2026-11-17_console_quant_microbench.md), [SD traffic](2026-11-18_falcon_w8_candidate_traffic.md), [transport screen](../../codesign/rdram_placer/falcon_w8_transport_gate_receipt.json), [held-candidate acceptance contract](2026-11-18_falcon_w8_testfs_acceptance.md).
- **Primary method evidence:** GPTQ/AWQ, QuaRot/SpinQuant/SignRot, QLoRA/NF4, any4/GPTVQ/SqueezeLLM/LQER, QuIP#/AQLM/QTIP, ParetoQ/BitNet, KIVI/KVQuant and Quamba2 are linked in the relevant answers. Their results are proxies unless a target model/result is explicitly identified.
- **Source of truth for local formats:** [rsp_numerics.py](../../experiments/quant_sweep/rsp_numerics.py), [falcon_n64.py](../../experiments/quant_sweep/falcon_n64.py), [tick_plan_price.py](../../experiments/quant_sweep/tick_plan_price.py), [tick_falcon.py](../../experiments/quant_sweep/tick_falcon.py), [bench source](../../benchmarks/n64/rsp_weight_format_bench/main.c). The original [Tick overview](2026-11-17_tick_quant_format_pricing.md) and [attention limits](2026-11-17_attention_context_limits.md) are historical inputs; only the reconciled accounting above is current for this comparison.

## Appendix A: all registered formats and current Falcon pricing

**27 exact host IDs [PROJ, checked-in registry]** are mapped by current Tick. `fp32` and the ideal `t158_row` price entry are not additional registered host formats. Five rows have unpriced decoding: `w4c3_g32`, `nf4_g32`, `nf3_g32`, `c4_g32`, `c4_g16`.

All rows are **Falcon body format + tied W8 row head, ctx64, FP16 KV**. Ideal bpw is **[PROJ] at K=512**, with scale/row metadata; it is not actual serialized storage. Cycles/8 are **modeled [SIM-TICK] at K=512**, not the fixture timings in Appendix B. Matrix bytes are **[PROJ]**; token prices/savings are **[SIM-TICK partial]**. Unknown decode makes the displayed token price a partial floor within this model, not a validated achievable time.

| Format ID | Ideal bpw at K512 [PROJ] | Modeled RSP cyc/8 at K512 [SIM-TICK] | Matrix B [PROJ] | Partial token ms [SIM-TICK] | Saving vs W8 ms [SIM-TICK] | Status |
|---|---:|---:|---:|---:|---:|---|
| `w16_row` | 16.031250 | 2.913900 | 165,281,792 | 9,253.92 | -3,560.49 | Extrapolated; row scales omitted |
| `w8_lpv_row` | 8.031250 | 2.913900 | 91,327,616 | 5,455.16 | 238.27 | Extrapolated row ledger |
| `w8_luv_row` | 8.031250 | 2.913900 | 91,327,616 | 5,455.16 | 238.27 | Extrapolated row ledger |
| `w8_g32` | 8.531250 | 3.789100 | 95,966,336 | 5,693.43 | 0.00 | Analytic row + group epilogue |
| `w6_g32` | 6.531250 | 6.075200 | 77,411,456 | 4,740.33 | 953.10 | Assumed unpack |
| `w4_g32` | 4.531250 | 4.581407 | 58,856,576 | 3,787.24 | 1,906.19 | Extrapolated W4 g64 anchor |
| `w4_g64` | 4.281250 | 4.143807 | 56,537,216 | 3,668.10 | 2,025.33 | Legacy physical anchor; Falcon extrapolation |
| `w4m_g32` | 4.531250 | 4.581407 | 58,856,576 | 3,787.24 | 1,906.19 | W4 g32 timing; different clipping |
| `w4m_g64` | 4.281250 | 4.143807 | 56,537,216 | 3,668.10 | 2,025.33 | W4 g64 timing; different clipping |
| `w3m_g32` | 3.531250 | 5.675200 | 49,579,136 | 3,310.69 | 2,382.74 | Assumed unpack |
| `w2om_g32` | 2.531250 | 6.755200 | 40,301,696 | 2,834.14 | 2,859.29 | Analytic 2-bit + epilogue |
| `w4o_g32` | 4.531250 | 4.581407 | 58,856,576 | 3,787.24 | 1,906.19 | Odd-grid correction assumed in sums |
| `w3_g32` | 3.531250 | 5.675200 | 49,579,136 | 3,310.69 | 2,382.74 | Assumed unpack |
| `w3o_g32` | 3.531250 | 5.675200 | 49,579,136 | 3,310.69 | 2,382.74 | Assumed W3 timing |
| `w2o_g32` | 2.531250 | 6.755200 | 40,301,696 | 2,834.14 | 2,859.29 | Analytic 2-bit + epilogue |
| `w2o_g16` | 3.031250 | 7.630400 | 44,940,416 | 3,072.41 | 2,621.02 | Analytic 2-bit + g16 epilogue |
| `t_g32` | 2.531250 | 6.755200 | 40,301,696 | 2,834.14 | 2,859.29 | Analytic, 2-bit ternary |
| `t_g64` | 2.281250 | 6.317600 | 37,982,336 | 2,715.00 | 2,978.43 | Analytic, 2-bit ternary |
| `t_row` | 2.031250 | 5.880000 | 35,662,976 | 2,595.86 | 3,097.57 | Analytic, 2-bit ternary |
| `nf4_g32` | 4.531250 | Unknown decode | 58,856,576 | ≥3,787.24 | ≤1,906.19 | LUT unknown; downstream W16 assumed |
| `nf3_g32` | 3.531250 | Unknown decode | 49,579,136 | ≥3,310.69 | ≤2,382.74 | LUT unknown; downstream W16 assumed |
| `w4c3_g32` | 4.531250 | Unknown decode | 58,856,576 | ≥3,787.24 | ≤1,906.19 | In-lane cubic decode unknown |
| `bfp4_e3_g16` | 4.218750 | 5.019007 | 55,957,376 | 3,638.31 | 2,055.12 | Assumed W4 + shift epilogue |
| `bfp4_e3_g32` | 4.125000 | 4.581407 | 55,087,616 | 3,593.64 | 2,099.79 | Assumed W4 + shift epilogue |
| `bfp3_e3_g16` | 3.218750 | 5.675200 | 46,679,936 | 3,161.77 | 2,531.66 | Assumed W3 + shift epilogue |
| `c4_g32` | 4.531250 | Unknown decode | 58,856,576 | ≥3,787.24 | ≤1,906.19 | Mu-law lookup unknown |
| `c4_g16` | 5.031250 | Unknown decode | 63,495,296 | ≥4,025.51 | ≤1,667.92 | Mu-law lookup unknown |

**Metadata rules [PROJ, `Fmt.bpw`]:** ordinary code bits are `ceil(log2(level_count))`. Group-Q6 formats add `16/group + 16/K` bits; row formats add `16/K`; BFP adds `3/group + 16/K`. Thus ordinary ternary occupies two code bits; the C4 grid has fifteen levels but still requires four code bits. Actual padding and codebook/framing bytes must be added separately. At K=768 the row-base contribution is **0.020833333 bpw**, rather than **0.031250 at K512 [PROJ]**.

**W16 caveat:** the table deliberately shows the reproducible current Tick output with missing row scales; §0 gives the metadata-corrected analytical result. The source's “physical anchor” label for W4 g64 means a legacy kernel calibration followed by Falcon extrapolation, not a full-format physical Falcon result.

**Partial-stage caveat:** for cubic/C4, the known RSP subtotal includes the W8 head and omits unknown body decode; it is not a zero-cost body. NF rows retain downstream W16-GEMV assumptions but have unpriced expansion. The serial modeled sum is absent for these partial rows. LUT SP-DMA expansion factors are assumptions and even scale metadata in the simplified model; they are not packer receipts. No new physical constant was inferred from the fast microbench.

## Independent first-pass source audit and deciding gaps (2026-11-18)

The initial source-audit pass covered the existing seven-question synthesis without a new model run, emulator capture, hardware run, or timing calibration. The owner-selected continuation below adds host work; the coverage and gap tables incorporate that evidence. The original Monad-first TASK was superseded by the owner's Falcon-H1-Tiny-90M decision; retain Monad as a comparison, not a substituted Falcon quality result. The lane's `GOAL.md` still labels T1–T7 **deep**, and the earlier `CURSOR.md` saturation rule (two consecutive topic-focused no-new-mechanism rounds and three final qualifying broad rounds) was **not demonstrated**. Later round-71 review, lead integration, and 22 prior-review host tests complete the decision draft but do not retroactively establish literature-search saturation. No format deployment or physical acceptance is inferred.

### Seven-question coverage check

| Owner question | Strongest directly applicable evidence | Remaining inference to test |
|---|---|---|
| 1. CPU/cache/PI/SP | NEC VR4300 CDE semantics [LIT]; Nintendo memory §3.6 [LIT]; corrected P3 CPU paths [PHYS] | No measured Falcon entropy/weight feeder or CPU+PI+SP end-to-end schedule; CDE is not a cart-speed multiplier |
| 2. RDP/TLUT | SGI RDP command and Nintendo CI/TMEM rules [LIT]; four failed silicon output tests [PHYS] | CI palette expansion into a *verified* tensor byte stream and its RDRAM/DMEM round trip; no throughput credit |
| 3. LPV/LUV and ACC | SGI packed-load narratives with documented ACC/VSAR discrepancies [LIT]; pinned Ares contract [EMU/source]; narrow LPV/LUV fixtures [PHYS]; complete W8 host oracle [HOST-TEST] | Compiled Falcon group epilogues, ACC/flag correctness and physical signed-domain conformance; rotation/low-rank quality and complete scheduling |
| 4. FP/nonuniform | OCP MXFP4 and QLoRA/NF4 [LIT]; recovered Monad and completed matched Falcon cubic/NF4 comparisons [PC] | Matched uniform-W4 control, exact level/scale decoding and *complete* per-8 cost; BFP-e3 is not MXFP4 |
| 5. W3/W2/ternary | Failed saved Falcon whole-body PTQ [PC]; ParetoQ/TWLA and related low-bit research [LIT] | No qualified Falcon QAT or selected-layer low-bit plan; bitmap/trellis/codebook unpack and scale overhead unpriced |
| 6. Packed dots/MPEG | SGI VU/SU instructions [LIT]; restricted slab kernels and six supplied MPEG cases [PHYS] | Full signed-domain per-8 MAC, flags/ACC, DMEM/IMEM, DMA and downstream correctness; not a measured token gain |
| 7. KV/recurrence | Distinct Monad scaled-KV and Falcon windowed-KV host protocols [PC]; hybrid geometry [PROJ] | Falcon per-head scaled Q15, K16/V8, independently isolated conv1d/SSM precision and recurrent error over free-run |

### Monad comparison: protocol must travel with each KL

| Saved evaluation | Direct result [PC] | Why it is not interchangeable |
|---|---|---|
| `Tensor64-Private/results/quant-sweep/g32/monad/Monad.summary.json` | W8 KL **0.001074842**, W6 **0.016658423**, W4 GPTQ **0.145273230**; 200 items / 6,254 tokens and 20 generated examples | The pinned g32/128-cap sweep, with its own scoring and packing configuration |
| `Tensor64-Private/results/quant-sweep/Monad.summary.json` | Earlier g64 GPTQ KL **0.165177213**; 200 items / 6,254 tokens, 8 generated examples | G64 and the earlier generation cap differ; not evidence of W4 g32 or cubic behavior |
| `b-5fbif8-monad-n64-quant/summary.{F1,F3}.json` and recovered `t64-numerics-design/w4c3-monad/summary.c3.json` | W4 g32 **0.1419**, NF4 g32 **0.1006**, W6 g32 **0.0099**, cubic `w4c3_g32` **0.1149** [PC, original saved measurements] | Calibrated arithmetic/headroom protocol differs from older g32 JSON; full-prompt teacher forcing. Receipt recovery and generation replay are complete below; the discarded variant logits prevent independent KL recomputation |

The separate Monad *KV-only* host comparison supports scaled `q15_h64` and `int8_h64` under that protocol; Falcon's 24-prompt windowed experiment shows materially worse INT8 free-run agreement. Neither implies a shared production KV choice. All quality figures in this table are **[PC]**, never silicon measurements or task-answer correctness scores.

### Source provenance and conflict dispositions

- **[LIT, primary manuals]** NEC *VR4300-family User's Manual*, U10504EJ7V0UMJ1, 7th ed. (2000), source record `n64-reference/manuals/mips/VR430X_SOURCE_NOTES.md` (PDF SHA-256 `b7c1900f1707a4b238ebd82af1669e9628e4df4875ceabfa012a9d95b4716b75`); SGI *RSP Programmer's Guide*, cover v1.1/internal footer rev 1.0, `n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md` (PDF SHA-256 `6ec646ba9bd836af9aa30ae90099af55dbaf291fbd8b39ff8be5664ada3bd668`). Preserve edition discrepancy and rights restrictions. CDE, DMA setup, lane/ACC and hazards describe **programming contracts**, not measured speeds.
- **[LIT, documented historical throughput only]** Nintendo-attributed PI manual v5.1 gives Game Pak 5 MB/s average and 50 MB/s peak (`n64-reference/manuals/nintendo/PI_HARDWARE_CONFIGURATION_SOURCE_NOTES.md`, captured HTML SHA-256 `5a53b89c5aa9f2f084808aec03dac13dbebe6eaff4168ff777939524f90445d3`). These figures are not the physical SC64 PI reference or a rate for synchronous SD service. The 1996 NU6-06-0030-001G programming manual is explicitly a draft; its `Meg/sec` typography is not an independent calibrated experiment.
- **[Source correction]** Lane `sources/S59.md` casually attributes Legend of Elya's current ternary model to synthetic TinyStories. The saved `sources/S131_train_sophia_v8.py` instead contains an in-script, multi-persona response dataset and defaults `QAT_BITS = 0`; subsequent author-reported QAT is a separate run. Its current ternary/RSP throughput is **[EMU/author report]**, not a hardware-measured N64 transfer. The separate 64GPT reports concern a different GRU/kernel and also identify Ares in their detailed verification sections (`sources/S65.md`, “Hardware verification”; `sources/S67.md`, “Verdict”). Their “hardware-verified” headings do not establish physical-console evidence; retain **[EMU/author report]**.
- **[PHYS, scope-limited correction]** The older `n64-research/skills/n64-numerics/PROBES.md` flags VMULQ/VMACQ/VRNDP/VRNDN silicon support as unknown; the newer ROM `c1c8642c` records **6/6 supplied physical cases** matching Ares. This resolves *those fixtures only*, not every encoding, selector, flag, corner case or a complete useful per-8-MAC ML implementation.
- The lane's original `sources/S1.md`, `S2.md`, `S12.md`, `S50.md`, `S80.md`, `S168.md`–`S173.md` and the pinned N64 corpus remain the source passages; the machine-readable `final-review-receipt.json` retains hashes of the local executable/pricing/quality evidence. Later higher-level reports and external papers stay labeled [LIT] or [PROJ], not silently promoted to [PHYS].

### Prioritized unresolved evidence, not adopted performance

1. **Host quality and provenance:** the Monad raw-receipt recovery and four-arm W8/W6/cubic/NF4 Falcon ctx64 comparison are complete below. Selected W6 projection allocations, a matched uniform-W4/rotation comparison, broader task-answer evaluation and actual serialized bytes remain follow-ups. Original Monad variant logits and source-time Hessian/cache provenance are absent; present receipt validation cannot reconstruct those missing facts [PC/PROJ].
2. **Full kernel correctness:** the complete W8 grouped body/row-head host arithmetic and staging oracle is implemented and tested below. A compiled grouped RSP scale/reduction schedule, instruction/flag hazards, DMA boundaries and parity against this oracle remain unvalidated. Microbench cycles/8 cannot be re-labeled as Falcon throughput [HOST-TEST then separately admitted EMU/PHYS].
3. **Transport and Tick:** measure or source-audit serialized SD requests, cache/PI/SP overlap, head/embedding duplication, nonmatrix operations, and the distinct CPU versus RSP service paths. Fix W16 missing scale bytes and price five uncosted nonuniform decoders before admitting their modeled speed gains [PROJ/SIM-TICK only until calibrated].
4. **State/KV correctness:** test scaled Q15 and defined K16/V8 against FP16 on Falcon, then conv1d/history and recurrent state *separately* against FP32 full trajectories; isolate the legacy aggregate Mamba cost rather than allocating it as one GEMV [PC first].
5. **RDP and source saturation:** require exact CI4/CI8 output and clean teardown *before* owner-authorized silicon timing. The lane has not met its original topic-by-topic search-saturation criterion; additional paper searches cannot substitute for the four target experiments above.


## Continuation: recovered Monad cubic receipt

The owner-selected continuation closes the **raw receipt not located** gap from `8f308294e`. The original files were found outside the older quant-sweep directory, at `/Volumes/NVM/Tensor64-Private/results/t64-numerics-design/w4c3-monad/`; calibrated comparators are in `/Volumes/NVM/Tensor64-Private/results/b-5fbif8-monad-n64-quant/`. Original inputs remain unchanged. The reproducible audit, complete hashes and result are in lane `continuation/monad-receipt/{audit_monad_receipt.py,audit.json,RESULT.md}`; `audit.json` SHA-256 prefix is `fa67567f`.

| Body format | KL [PC, original saved measurement] | Top-1 [PC, original saved measurement] | Mean generated-token match [HOST-RECEIPT-VALIDATION] | Exact generations [HOST-RECEIPT-VALIDATION] |
|---|---:|---:|---:|---:|
| W4 g32 | 0.141879043090 | 0.802206587784 | 0.303167381031 | 0/30 |
| Cubic W4 g32 | 0.114882151708 | 0.823952670291 | 0.416782821058 | 1/30 |
| NF4 g32 | 0.100644531627 | 0.827470418932 | 0.283094979001 | 0/30 |
| W6 g32 | 0.009854198675 | 0.943236328750 | 0.595104842715 | 4/30 |

**Protocol [PC provenance]:** all four saved summaries specify GPTQ, exact MAC emulation, Q15 activations, calibration-derived headroom, FP32 KV and a W8 LPV row head. They cover **200 teacher-forced items / 6,254 answer tokens**, with **30** greedy-generation prompts. Teacher-forced scoring used the full prompt and answer; only generation had a **64-token total budget**. This is not the Falcon scratch-recomputed ctx64 protocol. The original exact argv, model snapshot and data hashes are absent. Calibration **128** is a source-code default, not verified original-run provenance; do not promote it to a measured setting.

**Independent validation [HOST-RECEIPT-VALIDATION]:** every saved per-prompt match, common-prefix and exact field for all four formats was recalculated from the retained generated IDs and FP32 reference tensor. All comparisons and aggregates passed. The source codebook was separately transcribed with scalar integer arithmetic and matched the archived cubic levels. The raw cubic summary records **4,082 / 22,046,883,840** counted saturation partials, ratio **1.8515088252943777e-7**; the run log rounds this to zero. The original variant teacher-forced logits/rows are missing, so KL, top-1 and loss are preserved original measurements, not newly reproduced values. Lower KL and better free-generation agreement do not have the same ordering here; neither measures judged answer correctness.

**Entropy [HOST-RECEIPT-VALIDATION]:** recounting **54,525,952** code symbols across **448** body matrices per format gives W4 **3.73893373819221 bits/code** and NF4 **3.9632607974985534 bits/code**, agreeing with the archived rounded figures. These zero-order code entropies exclude head weights, scales, row bases, framing, finite-stream overhead and decode cost. They establish neither achieved compression nor a latency saving. The original sampled pair-entropy columns were not validated and are not used.

**Raw locators:** `summary.c3.json` `e8356cae`, cubic generation JSONL `8b45719f`, `run.log` `3ac3a91c`, retained FP32 reference `1bf95959`, comparator Hessians `d421c2a5`. Full hashes are in the audit. Current `n64_sweep.py` is byte-identical to the claim commit `18f6ab679`; the receipt still lacks a stamp of the original running working tree. No new model inference, emulator run or console work was used for this recovery. The new Falcon comparison and full W8 host oracle have separate receipts and cannot inherit Monad quality or timing claims.

## Continuation: complete W8 grouped host oracle

The [independent oracle](../../experiments/quant_sweep/w8_grouped_oracle.py) and [focused tests](../../experiments/quant_sweep/test_w8_grouped_oracle.py) landed in `c958e112e`. This is a **complete host arithmetic oracle for W8 g32 body GEMV and the tied row-W8 head [HOST-TEST/source-derived]**, not a compiled grouped RSP kernel. It consumes the current T64FHW01 slab payload, validates group-major signed bytes, big-endian group scales and FP16 row bases, rejects unsupported K tails, and handles explicit row padding. Each group/row metadata word repeats the row base alongside its group scale; the oracle verifies that repeated bases agree. This serialized metadata differs from Appendix A's ideal layout with one base per row. A checked **352-byte [PROJ/layout]** activation/weight/scale/base tile is transposed into eight LPV output lanes inside a 4-KiB DMEM image; that is a staging reference, not measured transport or an instruction schedule.

**Numerical contract:** each body group starts VMUDH and continues VMADH, wraps ACC48 after every opcode, reconstructs signed HI:MD, floors the signed group-scale product before reduction, and retains a signed-64-bit row sum. Saturated VD is not substituted for the slice readout. The tied head accumulates the whole row before its single readout. Both activation profiles are explicit: the research path floors amax at `1e-8` and normally uses qmax **32767** with headroom; current scalar C normally uses qmax **2047**, and an all-zero vector has scale **1**. The small/zero-input difference is preserved. FP32 output conversion, including signed infinity on finite overflow, follows the current C contract. No model-quality change is inferred from these tests.

**Verified [HOST-TEST]:** the root run passed **15 tests in 4.915 s**, including all LPV byte patterns, signed extrema, group reset/cancellation, ACC wrap, scale bounds, negative rounding, wide reduction, invalid metadata and DMEM overlaps, synthetic K through **1536**, body and head overflow, and the two activation ranges. Native-C outputs are checked **bitwise in FP32**; Torch body/head comparisons use **rtol 1e-6 / atol 1e-7**, not bitwise equality. The saved-bank check ran without a skip: the complete Mamba `in_proj` slab has **1688 live / 1696 padded rows, K512, 976,896 B**; the head fixture covers its first **1024 rows, K512**, with each full row accumulated. This does not claim coverage of every model activation or every head row.

A constructed all-positive **64-column** head witness with code **127** and activation **2047** has pre-readout lane dot **4,259,332,096** and a negative modulo-32-bit result; the corresponding **g32** bound is **2,129,666,048 [HOST-TEST integer witnesses]**. This preserves a deliberate existing arithmetic behavior; it is not an observed activation-wrap rate and does not justify widening the production contract without a new quality evaluation.

**Manual discrepancy and adopted semantics [LIT; EMU/source]:** the pinned SGI PDF `6ec646ba` retains the cover-v1.1/internal-rev1.0 edition caveat. LPV p.188 and the VMADH/VMUDH narratives describe high-byte loads and shifted products, but multiply pseudocode on pp.265/276 truncates the product/ACC widths inconsistently. VSAR pp.315–316 describes selectors 0/1/2 and writes into ACC. Root visual inspection of the original PDF pages confirmed these forms; the discrepancy is not limited to text extraction. Rendered-page pins are retained with the source audit. The inspected [Ares implementation at `47bab688e68c`](https://github.com/ares-emulator/ares/blob/47bab688e68c2939fa15de8200d7e2d109e3dd2a/ares/n64/rsp/interpreter-vpu.cpp), preserved corpus file `563e7d8a`, corroborates full-product insertion at bit 16, finite-width accumulator slices and read-only VSAR selectors 8/9/10. The inspected [CEN64 `RSP_VSAR` at `e0641c8452a3`](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/rsp/vfunctions.c) independently agrees on VSAR; its selected corpus lacks the multiply-helper body, so no independent CEN64 multiply corroboration is claimed. These are source inspections, not new emulator runs or physical conformance. Full pins and dispositions are in lane `continuation/w8-oracle/source-audit.json`.

**Fixture provenance and scope:** tested current C SHA-256 is `f8d00d57`; the source digest was unchanged before and after the root test. Saved Mamba/head slab hashes are `98195077` / `d0427295`; whole-bank `ecfc7e7a` is an existing receipt, not a new whole-bank rehash. Full receipts and logs are in lane `continuation/w8-oracle/`. The oracle permits logical zero-padded head tails, while current C rejects zero-metadata head rows passed as live rows; the actual saved head has no partial rows, and C head-tail tests use unpadded rows. The Q6 epilogue/reduction, flags, hazards, IMEM fit and DMA schedule still need an executable grouped kernel and comparison against this oracle. No console, emulator or GPU work, N64 cycle measurement, or new timing calibration was performed.

## Continuation: matched Falcon ctx64 candidate evaluation

**Completed: 2026-11-18T23:20:43.926929+00:00 [run manifest].** The fresh FP32 reference and all four candidate arms are complete. Independent receipt validation is **PASS**, with no errors, warnings or missing arms. Retain W8 as the reference; neither cubic nor NF4 qualifies a replacement on these measured fidelity cohorts.

**Protocol [PC/source]:** the [instrumented evaluator](../../experiments/quant_sweep/falcon_n64.py), committed in `cbf552af`, evaluates snapshot `e6389502` on **100 held-out items / 2,700 answer tokens**, plus **30 PC prompts**. All candidates use GPTQ, the exact integer-MAC reference, Q15 activations, calibrated headroom, tied `w8_lpv_row` embedding/head, FP16 KV and FP32 convolution, recurrence and Mamba time-step controls. The FP32-weight reference shares the FP16-KV/FP32-state protocol. Teacher forcing recomputes each position from scratch with at most **63** input tokens. Greedy generation uses cached state within each prompt and at most `min(36, 64 - prompt_tokens)` new tokens. The actual held-out budgets are **23–36** tokens, with **80/100** permitting 36; all PC budgets permit 36 [HOST-RECEIPT-VALIDATION]. The two evaluation paths must not be conflated.

**Metric definitions [source]:** KL is token-weighted forward divergence from FP32 to the candidate, in nats per answer-token prediction. Top-1 is token-weighted agreement with the FP32 argmax across the **2,700** answer-token prediction positions, not target-answer accuracy. Bits per byte is the mean of per-item UTF-8-normalized losses. Generation token match is the mean across prompts of matching token positions divided by the longer of that prompt's candidate and reference generation lengths; exact means identical complete generated token lists. These are bounded-cohort fidelity measurements, not judged factual-answer quality.

**Cache lineage limitation:** this is matched evaluation of pinned candidate artifacts, not a fresh reconstruction of every quantized body or an isolated bit-width causal experiment. W8/W6 body caches and the shared head are copied: **216 + 216 + 1 files**, cache-manifest `4ed03b91`. The retained Hessian `845f69ef` is historically attributed to **64 calibration examples** by the original launcher/source/summary; the archive lacks a creation-time manifest binding it and the caches to exact original model/data hashes and calibration IDs. Existing caches were reused unconditionally, and the original sweep was killed/restarted. The current cohort `6eb32ce0` records 64 sequences, but no new Hessian fit was performed. Each arm freshly calibrates headroom on the current first **16** prompt-plus-answer sequences, capped at **512** tokens. These are **52–81** tokens in the pinned cohort, with **9/16** exceeding 63; they are not scratch-recomputed ctx64 windows [HOST-RECEIPT-VALIDATION]. Thus ctx64 describes evaluation, not this calibration sequence length. Cubic/NF4 body quantization uses the currently pinned checkpoint and that same retained Hessian. `CACHE_PROVENANCE.md` preserves the evidence and its limits; a new receipt cannot retroactively supply missing historical provenance.

**Repeated controls [PC; HOST-RECEIPT-VALIDATION]:** the new FP32 reference tensor is byte-identical to the prior ctx64 artifact: **353,938,517 B**, SHA-256 `cfae4b3b`. All reference generation records also match. Both completed W8 and W6 arms reproduce every precise prior quality/count/specification value, and each arm's two generation JSONLs are byte-identical across all **100 + 30** prompts. The comparison receipts are `w8_g32_exact-prior-comparison.json` (`7963044c`) and `w6_g32_exact-prior-comparison.json` (`139f105c`). This is fresh evaluation and headroom calibration of reused quantized controls, not fresh GPTQ reconstruction.

| Completed body candidate [PC] | Mean bpb | KL | Top-1 agreement | Held-out token match | Exact held-out | PC token match | Exact PC |
|---|---:|---:|---:|---:|---:|---:|---:|
| W8 g32 | 1.264956 | 0.001972 | 0.976296 | 0.856695 | 65/100 | 0.776634 | 19/30 |
| W6 g32 | 1.262566 | 0.024678 | 0.914815 | 0.492750 | 12/100 | 0.445011 | 6/30 |
| Cubic W4 g32 | 1.285302 | 0.225115 | 0.763704 | 0.255044 | 0/100 | 0.392030 | 3/30 |
| NF4 g32 | 1.298799 | 0.218914 | 0.762222 | 0.256713 | 0/100 | 0.330202 | 2/30 |

| Body [PC host evaluator] | Loss nats/token | Saturated partials / counted partials | Saturation fraction | Host build / evaluation seconds |
|---|---:|---:|---:|---:|
| W8 g32 | 3.833403 | 2,770 / 278,391,502,848 | 9.950016332e-9 | 19 / 2573 |
| W6 g32 | 3.828783 | 1,647 / 278,325,643,264 | 5.917528765e-9 | 19 / 2387 |
| Cubic W4 g32 | 3.890213 | 2,218 / 278,266,840,064 | 7.970766475e-9 | 50 / 2541 |
| NF4 g32 | 3.941608 | 2,149 / 278,370,333,696 | 7.719931831e-9 | 50 / 2359 |

These saturation counts are nonzero even though the short run log rounds their fractions to `0.0`. They count host-evaluator partials, not physical-console saturation or wrap incidence. Build/evaluation durations are recorded host elapsed times, not controlled throughput benchmarks or N64 timing.

**Paired interpretation [PC; HOST-RECEIPT-VALIDATION]:** W8 has **55** held-out outputs exact only for W8 versus **2** exact only for W6; **10** are exact for both and **33** for neither. For each of cubic and NF4 versus W6, the held-out counts are **0 both / 0 low-bit-only / 12 W6-only / 88 neither**. On the PC cohort, cubic versus W6 is **2 / 1 / 4 / 23**, and NF4 versus W6 is **1 / 1 / 5 / 23**, in that same order. NF4 versus cubic PC counts are **1 both / 1 NF4-only / 2 cubic-only / 26 neither**. Thus the candidates do not have a universal per-prompt ordering. NF4 has slightly lower KL than cubic, but cubic has higher PC token match and more exact PC outputs. Neither approaches the W8 reference on these cohorts; none of these comparisons judges the truth of generated answers.

**Receipt and execution scope:** lane `continuation/falcon-ctx64/run/manifest.json` (`faa7bcf8`) records completion and **20 final output files**. The raw `summary.matched.json` is `5e70ad3c`; independent `audit-matched.json` is `561e3b84`, **PASS**, no errors/warnings/missing arms. The auditor checked current source/model/tokenizer/config, data, tokenized cohort, Hessian and reused-cache pins, all final output hashes, and **865 qcache files**. Its **16 synthetic host tests** and the evaluator instrumentation's **3 synthetic regressions [HOST-TEST]** are recorded separately from the model-quality run. It reaggregates saved per-item loss/KL sums and top-1 counts and independently replays generation token comparisons; it does not reproduce model forward passes or reconstruct KL from independently retained candidate logits. Historical partial audit files remain archived as incomplete checkpoints, not final PASS claims. NF4 raw metric/held-out-generation/PC-generation hashes are `ef010bc3` / `0a5436bd` / `3e3df63c`.

Execution used one serial CPU process with **4 Torch threads** and **1 interop thread**, under the current owner rule for the approximately-90M CPU student. No GPU or SC64 lease, emulator execution, or physical-console run was used. The model process completed; no second model job was launched. Missing historical cache provenance remains a limitation of the PASS result.

**Costs remain separate [PROJ bytes; SIM-TICK times, partial]:**

| Body candidate | Ideal matrix bytes | PI ms | SP DMA ms | Priced RSP subtotal ms | Partial token ms |
|---|---:|---:|---:|---:|---:|
| W8 g32 | 95,966,336 | 4,929.45 | 283.16 | 659.54 | 5,693.43 |
| W6 g32 | 77,411,456 | 3,976.35 | 228.41 | 999.57 | 4,740.33 |
| Cubic W4 g32 | 58,856,576 | 3,023.25 | 173.66 | 97.77, head only | ≥3,787.24, decode unpriced |
| NF4 g32 | 58,856,576 | 3,023.25 | 545.57 | 529.62, downstream W16 assumed | ≥3,787.24, expansion unpriced |

Both nonuniform formats retain **431.80 ms attention** and the legacy **332.18 ms Mamba** term [SIM-TICK]; that legacy term is not a timing measurement of the selected FP32 state implementation. Cubic's modeled DMEM factor is **1**, with unknown body arithmetic. NF4 assumes off-RSP Q15 expansion and DMEM factor **4**, then an extrapolated W16 GEMV; its expansion cost is absent. The simplified factor also scales metadata, so the SP numbers are assumptions rather than complete packer/traffic receipts. Their identical partial token estimates result from PI dominating the priced stages, not equal complete decode cost. Serial modeled sums are **6,636.13 ms** for W8 and **5,968.32 ms** for W6, absent for cubic/NF4, and are not upper bounds on real latency.

The nonuniform matrix average is **5.1744 bpw [PROJ]**, including the fixed W8 head, distinct from the body-at-K512 **4.531250 ideal bpw** in Appendix A. No complete cubic/NF4 serialized bank was built. The raw summary's `fits` label is an abstract matrix-capacity screen, not verified full residency or SD service. [Pricing source](../../experiments/quant_sweep/tick_plan_price.py) SHA `5ff8e398` matches run-head `cbf552af`; it is a transitive dependency not separately copied into the run's pinned directory. The evaluator `1a84f76f` and Falcon pricing wrapper `e954b9d7` match their saved pins. Appendix A's **27** format rows, all existing cost qualifications and the distinct actual W8 serialized traffic remain in force.

## Verification from the prior final review, before this continuation

This section preserves the earlier review's test receipt. The owner-selected continuation and its model execution have separate receipts above.

**[HOST-TEST]** Current Tick suites passed **7 tests in 0.04 s**; RSP numerical references passed **12 tests**; scale-floor regressions passed **3 tests**, with **665.19 ms** host execution for that invocation. The combined command exited successfully in **3.48 s** as reported by Remote Desktop Commander. The Falcon model was not loaded for that prior review. It ran current Tick calculations, registry/metadata accounting and the exact accumulator reference; it did not claim a new emulator ROM run.

The Falcon numerical environment has Torch but no pytest; use the existing repo environment for pytest and the direct RSP test entry point. No packages were installed.

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:experiments/quant_sweep .venv/bin/python -m pytest -q -p no:cacheprovider experiments/quant_sweep/test_tick_falcon.py experiments/quant_sweep/test_tick_plan_price.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:experiments/quant_sweep /Volumes/NVM/AI_Agent_Runtime/venvs/t64-falcon-fp-20261117/bin/python experiments/quant_sweep/test_rsp_numerics.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:experiments/quant_sweep /Volumes/NVM/AI_Agent_Runtime/venvs/t64-falcon-fp-20261117/bin/python -c 'import runpy; x=runpy.run_path("tests/test_quant_sweep_scale_floor.py"); fs=[v for k,v in x.items() if k.startswith("test_")]; [f() for f in fs]; print(len(fs), "scale-floor tests passed")'
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:experiments/quant_sweep .venv/bin/python experiments/quant_sweep/tick_falcon.py
git diff --check -- docs/research_notes/2026-11-17_n64_numerics_design_study.md docs/research_notes/RESULT.md
```

A machine-readable source/format/arithmetic receipt is retained in the lane as `final-review-receipt.json`. It records source hashes, the full current grid, partial-stage flags, exact W6 templates and metadata corrections. Verification establishes the stated model and arithmetic, not decoder quality, complete implementation or device utilization.
