# Tensor64: training-to-inference architecture study for N64 + SummerCart64

Research date: 2026-10-03. This is an independent research assignment for the user. No implementation agent was contacted. No implementation file was changed, no checkpoint was downloaded, and no model, test, benchmark, ROM build, or emulator was run. Small official configuration/API responses and the existing pack's header/directory were read. All new counts below are analytical bookkeeping; all new latency and quality expectations are hypotheses.

The findings were presented to the user before repository changes. The user subsequently authorized committing this research report. This documentation-only check-in preserves the research-only scope: no implementation changes, builds, native tests, benchmarks or emulator runs. Falcon's default checkpoint, flags and bit-exact contract remain unchanged.

Units: MB = 1,000,000 bytes; MiB = 1,048,576 bytes. MAC means one multiply and accumulation, not two GPU FLOPs. RSP cycles use 62.5 MHz; CPU cycles use 93.75 MHz; existing COP0 telemetry uses 46.875 MHz. Numbers with exact bytes are format arithmetic, not measured timing.

## 1. Source-grounded architecture map and corrected premises

### Falcon is a parallel hybrid in every layer

The official Falcon-H1-Tiny-90M-Instruct configuration at revision `e6389502a0b12cd8da894b395ba5bf7436873b16`, the export script, and `falcon_decoder.c` agree on:

- Vocabulary 32,768; hidden width 512; 24 layers; SwiGLU intermediate width **768**.
- Each layer has **both Mamba2 and attention**, operating from the normalized hidden stream. There are not 18 Mamba-only and 6 attention-only layers.
- Attention: eight query heads and two KV heads, each 64 wide. Q/O are 512 wide; K/V are 128 wide.
- Mamba2: inner width 768, 24 heads × 32 channels, state dimension 64, one B/C group, depthwise convolution width 896 and kernel length four.
- Mamba input projection emits z[768], x[768], B[64], C[64], and dt[24]: **1,688 actual rows**, padded to 1,696 in the current pack. Its output projection is 768→512.
- Two width-512 RMSNorm parameter vectors per layer and a final norm. The checkpoint disables Mamba RMSNorm; it should not be added to the baseline ledger.
- Input embeddings and the output head are tied. Tying saves stored parameters, but the head still evaluates the full vocabulary unless an explicitly lossy shortlist is used.

Sources: [official pinned configuration](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/blob/e6389502a0b12cd8da894b395ba5bf7436873b16/config.json), [official model metadata](https://huggingface.co/api/models/tiiuae/Falcon-H1-Tiny-90M-Instruct), [Falcon-H1 authors' repository](https://github.com/tiiuae/Falcon-H1). Local cross-checks: `benchmarks/n64/falcon_decoder.c`, `experiments/open_checkpoints/export_falcon_h1_g64.py`, `experiments/open_checkpoints/export_smol_full_g64.py`.

One layer's execution dependency is:

```
hidden → norm/quantize ┬→ Mamba input → conv → decay/prep → scan/C-dot → gate → Mamba output ┐
                      └→ Q,K,V → RoPE → KV append → attention → attention output          ├→ residual
                                                                                         ┘
        → norm/quantize → FFN gate + up → SiLU × up → down → residual → next layer
last hidden → final norm → vocabulary head → selection → input row lookup for next step
```

The branches are algebraically parallel, but do not have two RSPs. Their vector work shares one RSP, and CPU preparation can only start when its inputs exist. The reference implementation also has sequential paths and optional lookahead paths; mathematical independence does not establish actual overlap.

### Exact parameter and pack reconciliation

| Category | Shape/count | Unique learned parameters |
|---|---|---:|
| Tied embedding/head | 32,768 × 512 | 16,777,216 |
| Mamba input | 24 × 1,688 × 512 | 20,742,144 |
| Mamba output | 24 × 512 × 768 | 9,437,184 |
| Attention Q/O | 24 × 2 × 512 × 512 | 12,582,912 |
| Attention K/V | 24 × 2 × 128 × 512 | 3,145,728 |
| SwiGLU gate/up/down | 24 × 3 × 512 × 768 | 28,311,552 |
| Norms, conv weights/bias, dt/A/D | 24 × 5,576 + 512 | 134,336 |
| **Total** | matches official BF16 safetensors metadata | **91,131,072** |

Dominant active matrix MACs per token are 90,996,736 before context-dependent attention and recurrence. Padded stored matrix slots are 91,095,040. Padding adds 98,304 zero slots, not learned capacity.

The existing `T64FHM01` pack is exactly **52,104,960 bytes**. Its directory, read without executing any exporter, gives:

| Stored component | Bytes |
|---|---:|
| INT4 matrix codes, including padding and tied head | 45,547,520 |
| Group metadata: BF16 scale + BF16 bias per 64 weights | 5,693,440 |
| **Matrix payload** | **51,240,960** |
| FP32 small-parameter region | 537,344 |
| Token table | 318,107 |
| Header, directory, prompt records, alignment | 8,549 |
| **Pack total** | **52,104,960** |

The code layout is group-major, then eight-row blocks; each big-endian u16 lane packs four adjacent column nibbles. Metadata is group-major u32 `(scale_bf16 << 16) | bias_bf16`. Effective matrix storage is **4.5 bits/slot**, with metadata 11.11% of payload, rather than an assumed generic symmetric-scale format.

The head payload is 9,437,184 bytes = 32 slabs × 294,912 bytes. Pinning five slabs uses 1,474,560 bytes and leaves a full-head matrix stream of **49,766,400 bytes/token**. Selecting 21 of the remaining 27 head slabs, with five pinned, leaves **47,996,928 bytes/token**. This selects 26 total slabs, not 28: the older seven-pinned study has a different accounting convention. With five pinned, six omitted slabs save **1,769,472 B**, not four omitted slabs/1,179,648 B. The actual issued ledger takes precedence.

Input embedding traffic is separate. `sd_embed` reads eight 256-byte eight-row code blocks plus eight four-byte metadata items: **2,080 requested bytes/token**, rather than a 288-byte logical row. Physical PI commands can incur extra alignment/setup costs for the tiny metadata reads. This exactly explains `SMOL_STEP rom_bytes=47,999,008` versus ring `bytes_issued=47,996,928`. Token-display reads are also separate and small. The input lookup does not stream another complete embedding matrix.

Small parameters are resident after initialization. Pinned slabs are streamed at startup, then still consume RDRAM→RSP traffic and GEMV cycles every token. ROM storage, active weights, requested bytes, actual issued bytes, and completed bytes are different counters.

### Problems in the existing notes that affect architectural decisions

1. **CPU cache:** Section 2's 16 KiB D-cache is wrong. The CPU has an **8 KiB D-cache**, a 16 KiB I-cache, and 16-byte D-cache lines. Section 9's 32-byte D-cache overwrite assumption is also wrong. [Nintendo memory/cache documentation](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro03/03-06.html); [NEC VR4300 manual, cache organization, printed pp. 201–203](https://manuals.plus/m/c715b005609cb524eac30be04209da9e3d2a168bee77d6662b81dc5561e014ce).
2. **Topology:** the handoff's 18+6 layer split is wrong for Falcon. That split does appear in the pinned Qwen3.5-0.8B text config; it must not migrate to Falcon.
3. **FFN width:** a Section 9 discussion uses 1,408/22 groups; this checkpoint uses 768/12 groups.
4. **Epilogue traffic:** `RSP_EPILOGUE_BUDGET.md` assigns RSP↔RDRAM intermediate dot traffic to cartridge PI and divides it by PI MB/s. Those are different DMA engines. Fusion may remove substantial RDRAM/SP traffic, CPU work, and serialization, but saves **zero cartridge weight bytes** merely by eliminating dot buffers.
5. **Cycle clocks:** that budget converts RSP cycles at COP0's 46.875 MHz in places. 46.2 million RSP cycles are 0.739 s at 62.5 MHz, not 0.985 s. Queue/CPU overhead must be counted on its own clock. Its overlay/projection counts also conflict with the decoder's 216 layer projections plus head slabs; recount commands from the graph rather than using 105 as a constant.
6. **Bandwidth:** Table 8a retains older modeled 24–36 MB/s rows beside the later ~18.49 MB/s active-transfer estimate. Those are scenarios, not physical measurements. The quoted one-second forecast cannot subtract compute from total latency below `issued_bytes / sustained_bandwidth`.
7. **Quality evidence:** the Phase 1 report provides useful negative results for *untrained perturbations* and diagnostic agreement. Eight short prompts do not establish instruction accuracy, factuality, or long-form coherence. The golden text itself contains false historical content; exactness is a software reference, not evidence of factual quality.
8. **Unsupported later claims:** `scripts/eval_lossy_compression_ffn_routing.py` literally assigns SNR, agreement, L2, coherence labels, and compression byte totals. It does not evaluate a model. Its “78.12% agreement” and “18.45 MB achieved” are not observations. It also mixes MB/MiB and inconsistently uses 19,350,000 versus 18,450,000 bytes. `scripts/eval_speculative_decoding.py` assigns acceptance probabilities and timings; its rejection decision is modeled, not a measured speculation trial. Neither script was run for this study.
9. **RDRAM isolation:** different physical regions may help arbitration, but cannot “completely eliminate” contention through the shared RCP/RDRAM interfaces. A one-microsecond cartridge seek penalty and bank/device speedups are unverified hypotheses. Likewise a 64-bit load/store does not guarantee eight external bytes moved every CPU cycle.
10. **Recurrence errors:** stable decay with bounded perturbations need not amplify errors exponentially. For `e_t = a_t e_{t-1} + δ_t`, `|a_t|≤a<1` gives a geometric error bound; near-one decays can still accumulate material bias. Whole-network feedback, normalization, and sampling add other failure mechanisms. The observed polynomial failures remain useful, but the universal mathematical claim is too strong.

`scripts/model_cost.py` is explicitly bookkeeping, not a latency predictor. It currently has no Falcon branch. Its default symmetric group-32 scales are not Falcon's group-64 affine pack. Its `memory_bytes_per_token_estimate` combines cartridge weight traffic and RDRAM state traffic, so dividing that quantity by PI bandwidth is invalid. Width multipliers can produce head dimensions that do not satisfy tiles or original constraints; rounding hybrid layer ratios is not an exact descendant specification. The pinned config manifest usefully records gated configs and source revisions; those restrictions should be retained.

## 2. Recommendation

**Start with Family F1: a 12-layer, width-512 Falcon-derived student, Mamba inner width 512/state 32, FFN width 512, and an independently trained rank-128 output head. Keep all its dense matrices INT4, replace group-affine scalar reconstruction with trained row/tile integer scaling, and pin the complete 32,768×128 output factor.** Its modeled issued traffic is **13.86 MB/token**, and its full-context allocation fits in 8 MiB at 512 tokens. This route preserves hidden width, tokenizer, attention projections, and a substantial portion of the checkpoint; it minimizes the amount of language competence that must be learned anew.

The credible fallback is **Family F2: a 20-block width-384 hybrid with 15 simple gated recurrent blocks and five attention blocks**, using INT2 only for FFNs initially. Its modeled stream is **14.49 MB/token**, and its small state permits more context or resident weights. Its larger active compute and much harder knowledge transfer make it a fallback, not an assumed quality improvement.

Family F3 provides a serious trained expert alternative with **12.77 MB/token**, while immediate block sharing is a particularly worthwhile cheap architecture ablation. Following the user's Colibrì suggestion, §5 specifies expert placement, caching, prefetch and their limits; §7 gives an eight-expert capacity variant with unchanged active weight issuance. F3 should receive a matched small training pilot, while F1 remains the lead because it has the strongest transfer path. Do not begin with entropy-coded ternary, tiny untrained vocabulary shortlists, or full-model from-scratch training.

Use **24 MB/s as the user's expected planning scenario**, 18.5 MB/s as the conservative scenario, and 36 MB/s as an optimistic sensitivity case. SummerCart64's official ~23.8 MiB/s claim describes its **microSD/USB loading paths** (~24.96 decimal MB/s), not sustained cartridge-memory→N64 RDRAM PI decode. A model pack fitting cartridge SDRAM can be loaded once and read over PI during decode; it need not read the microSD every token. At validated 24 MB/s, quality-preserving alternatives such as F2 with all-INT4 FFNs or a 16-layer F1 deserve reconsideration before adopting more aggressive quantization. [SummerCart64 official features](https://summercart64.dev/features.html).

No candidate is demonstrated to satisfy both quality and physical one-second latency. The recommendation is a feasible research sequence with falsifiable budgets. If F1 cannot retain useful quality after recovery, a 16-layer version and a **1.2–1.6 s/token** planning target are more credible than claiming one second from an undertrained smaller model. Recompute that estimate after hardware calibration.

## 3. Verified hardware and current-baseline facts

| Fact | Value | Evidence/status |
|---|---|---|
| CPU clock | 93.75 MHz | Official architecture: RSP 62.5 MHz and CPU:RCP 3:2 ratio in RSP guide p. 26 |
| COP0 Count rate | half CPU clock = 46.875 MHz | NEC manual p. 95; also log header |
| CPU I/D caches | 16 KiB / **8 KiB** | Official NEC cache organization |
| D-cache line | **16 bytes**, write-back/direct-mapped | Official NEC/Nintendo manuals |
| RSP | 62.5 MHz, eight 16-bit lanes, eight 48-bit accumulator slices | Official RSP guide pp. 26, 34–36 |
| IMEM / DMEM | **4 KiB / 4 KiB** | Official Nintendo programming manual §3.3 |
| RSP numeric resources | integer vector multiply/MAC, reciprocal/rsqrt approximations; no COP1 floating point | Official RSP guide §§2–3 |
| Absolute vector MAC issue ceiling | 8 × 62.5M = **500M MAC/s** | Theoretical, excludes every other instruction and stall |
| Available physical RDRAM | 8,388,608 bytes with Expansion Pak | Target specification; existing log reports same |
| SummerCart64 physical sustained rate | **Unknown** | No physical-console trace supplied or executed |
| SummerCart64 microSD/USB loading peak | about **23.8 MiB/s** = 24.96 MB/s | Official project feature claim; different transfer path from decode PI |
| PI rate scenarios | 18.5, 24, 36 **decimal MB/s** | Provisional estimate and sensitivity scenarios |
| Falcon official parameters | 91,131,072 | Official checkpoint metadata + tensor arithmetic |
| Existing pack size | 52,104,960 bytes | Read-only file stat/header/directory |
| Full head, five pinned slabs | 49,766,400 matrix bytes issued + input lookup | Derived from exact pack |
| K=21/five pinned matrix stream | 47,996,928 bytes | Derived; matches recorded issued ledger |
| Recorded qroofline step 10 | 138,810,628 Count ticks = **2.961 s** | Measured Ares guest, not console |
| Newer cached-activation step 10 | 136,595,796 Count ticks = **2.914 s** | Measured Ares guest; uncommitted log at inspection |
| New-family speeds | see §8 | Modeled only |
| New-family quality | **Unknown** | No student trained or evaluated |

Hardware sources: [Nintendo §3.3](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro03/03-03.html), [Nintendo §3.6](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro03/03-06.html), [Nintendo/SGI RSP Programmer's Guide](https://bukosek.si/hardware/collection/sgi-o2/n64-rsp-programmers-guide.pdf), [NEC VR4300 manual scan](https://bitsavers.trailing-edge.com/components/nec/mips/1995_NEC_VR4300_MIPS_RISC_Microprocessor_Users_Manual.pdf) and [searchable transcription of that manual](https://manuals.plus/m/c715b005609cb524eac30be04209da9e3d2a168bee77d6662b81dc5561e014ce). These are original manufacturers' documents hosted by mirrors, rather than secondary hardware summaries.

### Baseline telemetry provenance and interpretation

Primary recorded run: `benchmarks/n64/results/ares-mac-falcon-sc64-qroofline-k21-full24-2026-10-03.log`, introduced by commit **165cd83**. Log label `qroofline_full24`; libdragon `e356bf3`; GCC `16.2.0`; 14-token “What is gravity?” prompt; step `n=10`, output position 24; 24 generated tokens. Associated notes identify `PWD=3,RLS=1`, retimed INT4 GEMV, fast nonlinear LUTs, EPI_OPT, INT16 Mamba, ring/descriptor queue, K=21 and five pinned slabs, with the permuted pack. The log does **not** embed the complete compiler flags, ROM hash, or model-pack hash; treat that flag mapping as documented provenance, not a self-authenticating build manifest. A 24-token match on this prompt does not establish default global exactness.

| qroofline n=10 counter | Count ticks | Guest seconds | Interpretation |
|---|---:|---:|---|
| Total | 138,810,628 | 2.961 | End-to-end step |
| Exposed DMA wait | 28,127,668 | 0.600 | CPU waits, not all PI service |
| RSP GEMV bucket | 32,170,003 | 0.686 | Instrumented interval/wait, not a full RSP instruction trace |
| CPU epilogue | 47,864,710 | 1.021 | Scalar group reconstruction |
| Attention + Mamba | 19,989,973 | 0.426 | Combined bucket |
| Quantization | 7,151,105 | 0.153 | CPU conversion |
| Norm/activation | 1,965,176 | 0.042 | Instrumented bucket |
| Fine PI raw | 121,675,210 | 2.596 | Initiation-to-interrupt duration; inferred active rate ~18.49 MB/s |
| Head split | 19,686,579 | 0.420 | Included in total/component buckets; do not add again |

The qroofline `PI_ROOFLINE,n=10` row contains **383,975,424 bytes and 1,896 descriptors**, exactly eight steps' matrix traffic (8×47,996,928 and 8×237), not one step. Its `dma_ticks=973,357,680` similarly spans that window. Use the fine PI counter for the step duration or divide only when the window is established; do not mistake this aggregate for a 384 MB token.

The newer uncommitted `ares-mac-falcon-sc64-cachedact-k21-full24-2026-10-03.log` reports the same matrix bytes and prompt, total 2.914 s at n=10, quantization 0.084 s, RSP bucket 0.682 s, epilogue 1.023 s, and attention/Mamba 0.423 s. It supplies STEP and TOTAL roofline counters. One boundary has 237 issued versus 236 completed descriptors while 237 are consumed, showing why independent interrupt/snapshot counters require a drained, timestamped measurement window. The log's exact originating source revision and full flags are unknown; current base HEAD was 1084c46 with live changes during inspection. Do not upgrade this log to a reproducible physical baseline.

## 4. Dependency-aware cost model

### The schedule, rather than a sum of buckets

For matrix tile j, define PI completion `P_j`, RSP completion `V_j`, CPU epilogue completion `E_j`, and producer activation readiness `A_j`. A conservative event model is:

```
P_j = max(PI_free, descriptor_publication_j, ring_space_j) + bytes_j/R + setup_j
V_j = max(RSP_free, P_j, A_j, overlay_ready_j) + vector_and_SP_DMA_service_j
E_j = max(CPU_free, V_j) + epilogue_j
```

Norm, recurrence prep, nonlinear functions, attention and residual joins add explicit nodes. Tile j+1 may transfer while tile j computes, but a ring slot cannot be reused before every consumer releases it. A router publishes selected expert addresses only after its hidden input and score computation; that dependency cannot be erased by assuming an earlier layer's heuristic has selected the same expert.

For new row-scaled kernels, the RSP node includes accumulation and final normalization. There is no scalar per-group FPU reconstruction node. CPU work is reduced to descriptors, small nonlinear/LUT work, norms where needed, and orchestration. The resident output factor is still a terminal RSP node after final hidden readiness.

An illustrative tile pipeline is:

```
PI : fetch tile A ─ fetch B ─ fetch C ─ fetch next projection before its activation is ready
RSP:               GEMV A ─ GEMV B ─ GEMV C ─ final scale/requant ─ next projection
CPU: publish DMA; normalization/conv prep when inputs exist; residual/nonlinear joins
                      [baseline has a CPU epilogue after each relevant GEMV]
```

Parallel work still contends for RDRAM. PI service, SP DMA service and CPU memory costs cannot all independently sustain their isolated peak rates. Overlay loads use SP/RDRAM, not PI, if microcode is resident in RDRAM.

Two useful bounds are:

`T ≥ max(B_issued/R, RSP_service, CPU_service, dependency_path)`

and the deliberately pessimistic serialized envelope `T ≤ B_issued/R + total_compute + setups` for a competent implementation without extra retries. These are not predictions. The planning ranges in §8 additionally assume overlapped tiles and bounded dependency bubbles. A later trace-driven event simulation should replace that approximation; no such benchmark or simulation was executed here.

### One-second byte budgets

| Sustained rate scenario | Mathematical one-second PI limit | Safer 65–80% transfer-service allocation |
|---|---:|---:|
| 18.5 MB/s | 18.5 MB/token | **12.0–14.8 MB/token** |
| 24 MB/s | 24 MB/token | 15.6–19.2 MB/token |
| 36 MB/s | 36 MB/token | 23.4–28.8 MB/token |

The safer column reserves 0.20–0.35 s for exposed joins, setup, a resident head tail, imperfect overlap and contention. Compute can overlap transfer, so this is a design heuristic, not a theorem that all compute must fit in the reserve. **12–15 MB is a prudent first target at 18.5 MB/s**; 18.45 MB leaves practically no margin and is not a credible one-second execution budget by itself.

The current full-head/five-pinned PI floor is 2.690, 2.074, and 1.382 s at the three rates. The K=21 floor is 2.594, 2.000, and 1.333 s. Thus even 36 MB/s is insufficient for one token/second with this byte stream, regardless of how fast epilogue code becomes.

### RSP efficiency and DMEM/IMEM accounting

The 500M MAC/s ceiling is one MAC instruction per cycle in all eight lanes. Existing INT4 unpacking also issues vector loads, VANDs, multiply-based shifts, accumulator extraction, stores and queue/DMA work. Each four-column packed word needs extraction before dot accumulation because VMUDL overwrites the accumulator. The current retimed kernel stages four LQV loads to avoid hazards, unpacks sixteen column vectors, then performs uninterrupted VMUDH/VMADH chains.

Dividing ~91M matrix MACs by the recorded 0.707 s full-head RSP bucket gives ~129M MAC/s, around 26% of the ceiling. This is only an effective guest-bucket ratio: wait instrumentation, SP DMA and overlap prevent interpreting it as measured physical instruction utilization. It is nevertheless much more grounded than assuming 500M sustained MAC/s.

For the proposed row-scaled kernels, planning assumptions are **3.5–5 vector instructions per eight weight MACs for INT4**, and **4–6.5 for INT2**, followed by a 1.05–1.30 issue/stall/control inflation and explicit non-GEMV work. These ranges include code loads, multiply shifts/masks, MACs, VSAR extraction, carry-aware partial accumulation, and a final row-scale pass. They are instruction-budget hypotheses, not measured new kernels. INT2 can save PI bytes while costing more RSP instructions.

Proposed DMEM layout for K≤768: activation vector 1,536 B, two 512 B code buffers, 128 B running partials, 256 B output staging, 256 B scales/constants, and 512 B queue/control space = **3,712 B**. This leaves 384 B, not several extra kilobytes. Recurrent/attention kernels use separate overlays with their own layouts. The resident queue occupies some IMEM: a program gets less than all 1,024 instruction slots. Fused INT2/INT4 unpack + normalization must be statically counted before implementation. Plan 30–50 GEMV/mixer/attention overlay transitions per token, up to roughly 0.12–0.20 MB of IMEM transfers if each transition loads 4 KiB, plus saved DMEM state; setup latency must be measured. These bytes are SP/RDRAM traffic.

## 5. Architecture survey through an N64 lens

| Candidate idea | Modeled issued bytes/token | Compute implications | State at 512 positions | Training / quality risk | N64 difficulty |
|---|---:|---|---|---|---|
| Exact current Falcon, five head slabs pinned | 49.77 MB | ~91M matrix MACs + recurrence/attention | ~3.6 MB mutable state with int8 KV/int16 SSM | No model recovery; existing reference | Existing implementation; cannot reach 1 s at given rates |
| Full Falcon INT2 + row scales | about 21–25 MB depending residency/protected tensors | Still ~91M MACs; INT2 unpack can increase cycles | Same large state | QAT required; severe tiny-model quantization risk | New pack/kernel; generally misses 18.5 MB/s budget |
| F1 structured Falcon student + resident rank-128 head | **13.86 MB** | 31.49M matrix MACs | ~2.06 MB including KV scales/conv | Moderate/high recovery risk; strongest transfer path | Moderate |
| F2 diagonal recurrent hybrid, INT2 FFN | **14.49 MB** | 41.35M matrix MACs; cheap recurrence | ~0.43 MB | High: language memory may be inadequate | Moderate/high |
| F3 four routed experts, top one + shared expert | **12.77 MB** | 29.24M active matrix MACs; router dependencies | ~0.34 MB | High: router collapse/undertrained experts | High, but expert reads are large contiguous records |
| Immediate shared blocks, width 384, 8 unique/16 effective blocks | about **6.40 MB** with resident output factor | ~29.21M repeated matrix MACs, no “free” repeated compute | about F3 state; each logical block needs its own history | High; unique body capacity only ~12.48M | Moderate; ~0.9 MB temporary block residency |
| Small Gated DeltaNet hybrid substitution | ~11–15 MB with same FFN/head budget | 4×matrix-state element operations; smaller projections can save bytes | ~0.35 MiB recurrent state for 15×6×32×64 INT16, plus KV/conv | Higher transfer/numeric risk, possibly better retrieval than diagonal | High: normalization and state-tile proofs |
| RWKV-7 with small heads | Architecture-dependent, target 12–15 MB | Decay + state-vector contraction + rank-one correction + write + output; low-rank gate projections also count | width 384/head 32 gives 12,288 state elements/layer | High; released checkpoints are larger than target | High, matrix state and multi-stage update |
| Trained ternary in fixed two-bit slots | ~same code bytes as INT2, protected tensors extra | Sign/zero extraction still needed; no automatic SIMD-add win | Unchanged unless topology changes | Native ternary/QAT needed; 2B results do not establish 50M quality | Moderate/high |
| Five-trit byte coding | Codes ~20% smaller than two-bit slots | CPU/table decoding can dominate; extra unpack remains | Unchanged + expansion buffers | No quality benefit from entropy coding itself | High; reject as initial execution format |
| Learned two-stage/hierarchical head | ~0.2–1 MB head issuance if output factor is not resident | Coarse router + selected fine branches | Small | Rare-token/conditional classifier risk | Moderate; no unconditional exact argmax guarantee |

All byte entries beyond the baseline are modeled. No quality percentage is asserted for a proposed family.

### Dense hybrid shrink and depth/width selection

Falcon's FFN accounts for 28.31M weights, not the entire body. Reducing only FFNs leaves Mamba's 30.18M projection weights and attention's 15.73M. A useful shrink therefore combines depth, FFN width, inner/state dimensions and head rank. Preserve width 512 first to retain residual alignment. Width 384 is a second step requiring slicing or learned bottlenecks everywhere, and can cost more recovery training than the extra bytes justify.

Deep/narrow networks and immediate shared blocks are motivated by [MobileLLM](https://arxiv.org/abs/2402.14905). Its reported mobile latency overhead does not transfer to N64: a reused block still performs another GEMV and has another logical recurrent/KV state. Sharing saves cartridge bytes only if the block is kept in RDRAM through consecutive applications. Non-adjacent reuse of a nonresident block saves ROM size but can save **no** issued bytes.

For the table's shared variant, use 16 logical blocks: 12 recurrent and four attention, paired into six unique recurrent and two unique attention blocks, with FFN width 512. Each unique block is applied twice immediately with distinct logical state and small repetition/position conditioning. Unique body matrices total 12,484,608; repeated body MACs total 24,969,216; the rank-128 head adds 4,243,456. With INT4 row metadata, temporary residency lets each unique block stream once: 6,396,624 bytes/token including the input row and excluding the pinned output factor. The largest recurrent block is ~0.90 MB packed. This is an excellent ablation, but effective depth does not recreate the knowledge capacity of independent weights. Budget both logical states, not one shared state.

### Recurrent alternatives and their real state costs

Mamba2 has state `[inner_channel, N]`, not one scalar per hidden unit. Current Falcon stores 24×768×64 = 1,179,648 elements: 2,359,296 B INT16 or 4,718,592 B FP32, before row scales and conv history. An INT16 read/write pass alone is **4.719 MB/token**; the scan also loads B/C and coefficients and writes dot outputs. The F1 shrink reduces its main state R/W to 0.786 MB/token. [Mamba2 paper](https://arxiv.org/abs/2405.21060); [official implementation](https://github.com/state-spaces/mamba).

F2's recurrence is deliberately simpler: one state per expanded channel, `s' = (1-g)s + g u`, plus an output gate and short conv. With 15×768 INT16 states, state capacity is 23,040 B and state R/W 46,080 B/token. Its training rationale comes from gated diagonal recurrence, [Griffin](https://arxiv.org/abs/2402.19427), and minimal recurrent units [Were RNNs All We Needed?](https://arxiv.org/abs/2410.01201). F2 is a new variant, not a claim that these papers validate its exact 54M topology or instruction quality. Diagonal memory can fail associative retrieval, copying and long-distance binding.

For a concrete Gated DeltaNet option at width 384, use six heads, key/query dimension 32 and value dimension 64: 12,288 state entries/layer. Fifteen layers need 368,640 B INT16 and 737,280 B minimum state R/W. Q/K/V dimensions are 192/192/384; output gate 384; beta/decay 12. Their projections plus output use `(768+384+12)×384 + 384×384 = 594,432` weights/recurrent block, before conv, norms and scalar parameters. This is **smaller** than F2's 1,179,648 recurrent projection weights; it merits a matched pilot, not dismissal on state alone.

Writing state as value×key, a gated delta update is `S' = a S + b (v - a S k) kᵀ`, followed by `o=S'q`. Per head it needs S·k, elementwise decay, a residual outer product and S'·q: roughly four products per state entry plus vector/scalar work. Key/query L2 normalization and beta/decay quantization are essential. Eight value rows × 32 keys × INT16 = 512 B; keeping this tile locally allows contraction, update and output with one state read/write rather than two complete external passes. It is not a cheap elementwise Mamba scan. [Gated DeltaNet paper](https://arxiv.org/html/2412.06464v1).

The pinned Qwen3.5 config is an instructive negative hardware example: 18 linear layers × 16 value heads × 128 keys × 128 values = 4,718,592 state elements, **18.875 MB FP32**, and 37.75 MB state R/W/token. That recurrent state alone exceeds N64 RDRAM. “Constant memory” does not mean small memory. The official Granite hybrid config similarly has 28 Mamba blocks × 1,536 inner × 128 state = 5,505,024 elements, ~22.02 MB FP32. Neither is a drop-in N64 candidate.

RWKV-7's generalized delta form combines a diagonal decay with a rank-one correction and a write. At width 384/head 32, 12×32² = 12,288 elements/layer; 16 layers need 393,216 B INT16 and 786,432 B state R/W. A width-384/head-64 version doubles those quantities. It needs approximately five matrix-element multiply/contraction operations per update/output, additional time-mixing vectors, learned low-rank gate/value adapters, normalization and nonlinear functions. Quantizing the diagonal-plus-rank-one transition must preserve its stability constraints; independently clipping terms can break them. [RWKV-7 paper](https://arxiv.org/html/2503.14456v1), [authors' training/inference code](https://github.com/RWKV/RWKV-LM).

Additional work through the research date includes [Kimi Linear/KDA](https://arxiv.org/abs/2510.26692), [Olmo Hybrid](https://arxiv.org/abs/2604.03444), and [2026 comparative linear-attention experiments](https://arxiv.org/abs/2607.07953). These support studying retrieval versus recurrence and implementation complexity; the comparative paper explicitly does not report inference-speed benchmarks. [Complex KDA, September 2026](https://arxiv.org/abs/2609.24797) permits signed gates and a wider delta coefficient while retaining a constrained non-expansive transition. That can improve expressivity but requires a fresh fixed-point stability proof. It is a follow-up candidate, not the lowest-risk first kernel.

### Experts and cartridge access

F3 uses **trained** top-one routing with an always-active shared expert. Routing scores come from the current hidden vector, with supervised/distillation losses plus load balancing, router z-loss and a capacity policy. At decode, do not drop a token because a training-time expert capacity is exceeded. Track frequency, load, entropy and rare-domain specialization. The repo's failed untrained channel-energy gate is not evidence that trained experts cannot work.

An expert contains three matrices with 384×256 weights each: 294,912 weights, ~151 KB including row metadata. Its addresses are static. Store each expert as one contiguous record, then publish an up/gate range and a down range in execution order. A router therefore creates a dependency bubble, but not a disk-like seek. Measure PI command/setup costs and queue starvation; avoid hundreds of 256-byte scattered reads. Initial top-one routing avoids doubling active expert traffic. A top-two fallback adds roughly 2.42 MB/token across 16 blocks, pushing the provisional-rate budget near failure.

[MobileMoE, May 2026](https://arxiv.org/abs/2605.27358) supplies contemporary evidence for shared/fine-grained experts and staged QAT, but its published smartphone speedups and hundreds of millions of active parameters are not N64 evidence. The pinned MobileMoE-S card's 60/top-four expert arrangement and 128,256 vocabulary are far too large here; its noncommercial research license also matters for reuse.

### Colibrì-inspired execution and its N64 limits

Interpret “Colibri” as [JustVugg's Colibrì inference engine](https://github.com/JustVugg/colibri/tree/ce370e87d7b623d7759b52ec2007d75fc5b0e87e), audited at revision `ce370e87d7b623d7759b52ec2007d75fc5b0e87e` dated September 24, 2026. It separates resident weights from streamed experts, keeps each expert's matrices contiguous, overlaps reads and compute, and uses routing history for pins/cache placement. Batch unions read an expert once for multiple selected positions. These are useful execution ideas; its large-model host results do not predict N64 speed. [Pinned README](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/README.md).

Its lookahead predicts a future route from an earlier hidden state; it does not make the true future-layer router independent of intervening computations. Use predictions only to prefetch, then execute the true selected expert. Wrong predictions consume bandwidth and may evict useful records. [Pinned tuning documentation](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/docs/tuning.md). Cache-preferred routing is a separate optional policy that can change expert IDs. In top-one Tensor64, preserving the first-ranked expert leaves no substitutable slot. Any residency-driven replacement therefore becomes a changed model policy requiring training and quality evaluation. [Pinned CACHE_ROUTE documentation](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/docs/CACHE_ROUTE.md); [Mixture of Cache-Conditional Experts, TMLR 2025](https://arxiv.org/abs/2412.00099).

Concrete N64 translation:

1. Store F3's gate/up/down together in a **151,040 B expert record**, with aligned static offsets; DMA gate/up first and down afterward. Cartridge SDRAM random addressing differs from an NVMe seek, but PI setup, page behavior and useful sequential transfer size still matter. An N64 descriptor queue replaces threaded disk I/O; Linux `O_DIRECT`, SSD striping and NUMA policies have no direct analogue.
2. Budget the rank-128 output factor as resident first. F3's additional ~1.77 MiB can hold eight expert records comfortably: **1,208,320 B = 1.15234 MiB**, leaving ~0.62 MiB unassigned beyond the already included safety margin. Pins consume both capacity and SP traffic; they save PI bytes, not GEMV computation.
3. Compare eight permanently pinned shared experts with eight routed-expert pins or per-layer retained slots. Shared pinning saves **1,208,320 B every token**, reducing issuance to **11,559,632 B/token**. Total reservation becomes ~7.38 MiB. A small global LRU swept across sixteen independent layers can thrash even when routing repeats exactly: reuse occurs only after the other layers' accesses. Per-layer retention avoids that particular failure but covers fewer layers.
4. With eight static routed pins and balanced four-way usage, expected overall routed hit fraction is only 8/64=12.5%, saving ~0.302 MB/token. Holding eight records cannot serve more than eight of sixteen distinct layer records from the starting resident set per token; fixed shared pinning already earns that upper-byte saving deterministically. Specialized workload profiles may be useful for latency placement, but no hot-cache quality or hit-rate benefit is assumed.
5. For p pinned shared records, true routed hit fraction h, and unused/nonresident prefetched bytes W, the issued ledger is `B = 10,351,312 − 151,040·p + 2,416,640·(1−h) + W` bytes/token, before minor display/control reads. Cache and pins must fit the same allocation ledger. A prefetch accuracy of 70% with one guess per layer and no routed hits, for example, adds ~0.725 MB/token if every wrong guess transfers a whole record. This is illustrative arithmetic, not a measured prediction rate.
6. Publish actual router IDs, scores, selected bytes, hits, useful prefetches, wasted bytes, exposed stalls and held-out task results. A high “prefetch hit” percentage alone does not establish reduced total issuance or latency. Initial mode uses exact routing with prefetch disabled; add prediction only if its traced schedule repays extra bytes.

The eight-shared-pin variant has PI floors **0.625/0.482/0.321 s** at 18.5/24/36 MB/s. Its RSP MACs and state traffic are unchanged from F3. The §8 total-latency envelope must be recomputed with its true dependency schedule; subtracting PI service saved from total wall time would overstate the gain when compute already dominates.

Two further cautions challenge this recommendation. Colibrì's documented group-versus-row quantization failures are a reason to test **row/tile QAT early**, not assume whole-row INT4 works because it removes the epilogue; those PTQ outcomes concern other checkpoints and do not determine Tensor64 QAT quality. Also, [MoBE, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/431d53d513461ff155d5bc8faa9a440c-Abstract-Conference.html) motivates shared basis compression, but a compressed expert must execute through a factored graph, not reconstruct a full matrix on the CPU. A simple N64-specific comparison factors each 384→256 gate/up as 384→64→256 and down as 256→64→384: three × 64×(384+256) = **122,880 active weights** instead of 294,912 per expert. INT4 plus metadata is **65,792 B** per expert (61,440 code + 4,352 row metadata), but adds three serial intermediate-vector joins and a rank bottleneck. This independent rank-64 factorization is an analytical ablation inspired by the compression question, not a reproduction of MoBE's multi-basis algorithm or evidence of preserved quality. Shared bases only save issued bytes if their residency/reuse is explicitly scheduled.

### Vocabulary and tokenizer choices

The current tied head is 16,777,216 weights and 9.437 MB in the affine pack. An untied factorized head `logits = V(Uh)` uses:

| Rank | U weights | V weights | Total | INT4 codes + proposed 4 B/output-row metadata |
|---|---:|---:|---:|---:|
| 128 at width 512 | 65,536 | 4,194,304 | 4,259,840 | 2,261,504 B |
| 256 at width 512 | 131,072 | 8,388,608 | 8,519,680 | 4,391,936 B |

The full V factor at rank 128 is **2,228,224 B**, which can be pinned. U remains streamed in the worked budgets. A rank-256 V factor needs 4,325,376 B; it does not fit the same F1 ledger with headroom and full KV, so it must be partly streamed or the ledger redesigned. A factorization initialized from the teacher head is only an initialization, not proof that rank 128 preserves conditional logits. It restricts logit geometry and may especially hurt names, numbers and rare tokens. Input embeddings remain an independent 32,768×hidden table fetched by row; their ROM cost must not be omitted merely because V is smaller.

A learned hierarchy could use 256 clusters of 128 tokens, a width-512 coarse classifier (131,072 weights), and token logits conditioned on cluster. At INT4 a full direct fine branch costs ~33 KB; selecting four branches costs ~0.13 MB plus the coarse head. A true hierarchical probability model normalizes p(cluster)×p(token|cluster). Greedy token search must evaluate more than just the highest-probability cluster if another cluster can contain the highest token probability; pruning needs trained candidate recall or valid bounds. A two-stage approximation must measure rare-token recall and fallback frequency. This is different from static Zipf slabs. Since rank-128 V can already be resident, a hierarchy initially offers mainly less compute, not additional PI savings.

Start with Falcon's tokenizer and chat template for exact teacher/student token alignment. Do not change tokenizer and mixer simultaneously. A hypothetical 16K vocabulary at width 512 halves a tied table to 8.389M weights; rank-128 V becomes 2.097M weights. An 8K vocabulary quarters those tables. But smaller vocabularies can increase the number of decode steps needed for English, code, names and numbers.

If tokenizer A emits c characters/token and costs t seconds/token, use `seconds/character = t/c`; similarly use `seconds/word = total_decode_seconds / whitespace_or_defined_words`. A 0.8 s/token tokenizer producing 3 chars/token costs 0.267 s/char; a 1.0 s/token tokenizer producing 4 chars/token costs 0.250 s/char and is faster for useful text. These are illustrative arithmetic, not corpus measurements. Measure UTF-8 bytes/token, Unicode characters/token and words/token on held-out text; compare loss in bits/byte when vocabularies differ. New tokenizer training needs special/byte fallback handling, retokenized data and sequence-level or byte-aligned teacher supervision; tokenwise KL is not directly aligned.

## 6. Concrete N64-native numerics

### Common pack and activation contract

All three worked families use a **new checkpoint/pack version**, not a reinterpretation of Falcon's default file. Tensor records carry dimensions, precision, code offset, tile stride and scale policy. Header/descriptor storage is budgeted separately. Dimensions are multiples of 64 for reduction widths and eight for output tiles; F1's 1,104-row Mamba projection is a multiple of eight and need not inherit the old 32-row padding.

For an eight-output-row tile with input width K:

- INT4 codes: offset-binary u∈[0,15], signed q=u−8. One big-endian u16 per lane holds four adjacent input codes, using the existing nibble order. Code bytes/tile = 4K.
- INT2 codes: u∈[0,3], signed q=u−2. One big-endian u16 per lane holds eight adjacent input codes, low code first. Code bytes/tile = 2K. Zero has an exact code. The asymmetric integer range is intentional and trained.
- Metadata: **32 B/tile**, consisting of eight positive signed-INT16 Q15 scale mantissas (16 B), one signed shared exponent, one precision/flags byte, and 14 reserved/padding bytes. Thus metadata is **4 B/output row**, counted in every budget. Scale `s_r=(m_r/32768)·2^e`, with mantissas 1–32,767. Choose e so the largest row mantissa is normalized into 16,384–32,767; other rows may use smaller mantissas. Requiring every row to have a normalized mantissa would unnecessarily limit within-tile scale ratios to two. All rows in the tile share e; tiny mantissa underflow/precision loss must be measured during QAT.
- Scale once per row over the **whole K**, not per group. K=64 chunks are packing/compute chunks, not independently scaled groups. No learned floating zero point is used. Offset correction uses the activation sum once per row.
- Align records to 16 B, tensor beginnings to 64 B and descriptor transfers to legal PI/SP boundaries. Coalesce tile records into 16–64 KiB PI reads. An input-embedding table has a separate row-major layout: four-byte scale/header plus K/2 code bytes, padded to 16 B. Rows are 272 B at K=512 and 208 B at K=384.
- Base budget has no sparse outlier escape list. Protect whole tensors/tiles with INT4 where INT2 fails; each promotion has an explicit byte/MAC count. Random per-weight FP16 escapes would defeat simple scheduling. Nonmatrix norms, convs and biases use trained INT16/Q formats and are resident.

Activations are INT16 block-floating vectors with a shared exponent and integer codes clipped to ±8,191 for dense projections. Requantize after projections, residual joins, normalization and gated products. Accumulate residual alignment in INT32 before the final clamp. Scales/exponents are powers of two and trained/selected by the actual quantizer, not arbitrary BF16 operations on N64. Norms may initially use small CPU FP32 scalar reductions, then a matched integer/reciprocal implementation if justified; their cost is budgeted. No per-group CPU FPU dot reconstruction is allowed in the target design.

For the proposed integer contract, `round(z)=floor(z+1/2)` (ties toward positive infinity), including signed values; saturation clamps to the explicitly specified destination range. Integer softmax division uses floor before residual-mass assignment. Shift/add implementations must match these definitions for negative values. Table creation and training fake quantizers must use this rule rather than a framework's default ties-to-even rounding.

Packing offset-binary codes avoids an extra subtraction on every extracted coefficient: `D_r = Σ u_rk X_k − z Σ X_k`, where z=8 or 2. Accumulate exact signed-32 group partials in low/high vectors; VSAR extracts them, and carry-aware addition maintains the whole-row sum. Unpack VMUDL instructions overwrite the accumulator, so save partials before the next unpack segment. Apply each row's mantissa/exponent after all K is consumed. A low-unsigned/high-signed decomposition of D followed by VMUDN/VMADH forms a 32×16→48-bit product; the exact shifts, rounding and saturation must be audited against the manufacturer instruction semantics.

With K≤768, |X|≤8,191 and |q|≤8, `|D|≤50,325,504 < 2^26`; INT2's bound is 12,581,376. VMUDH/VMADH place integer products in the accumulator shifted by 16, so the relevant guarantee is that D fits signed 32 bits, not the naive claim that every dot can consume 48 unshifted bits. D×m is below 2^41 and fits a raw 48-bit multiply/normalization sequence. Final activations saturate deliberately; saturation counters and overflow flags are part of the checkpoint contract.

An explicit quality fallback is **shared group exponents without CPU reconstruction**: append a 16-byte block per output tile holding up to twelve signed group deltas for K=64 chunks (K≤768), common across its eight rows. Let `w_rk=q_rk·(m_r/32768)·2^(e+d_g)`, initially restricting d_g to [−3,0]. Extract each group's signed32 dot, apply its trained power-of-two shift/rounding with RSP multiply/shift and carry-aware vector operations, then add to the row accumulator; apply m_r only once at the end. Negative deltas preserve the above absolute dot bound. This adds **2 B/output row**: 172,160/232,192/194,816 active payload bytes for F1/F2/F3 respectively (and matching stored metadata for unused F3 experts). The pinned V factor grows by 65,536 B, so net issuance increases by 106,624/166,656/129,280 B/token after residency. RDRAM reservation increases by 0.0625 MiB plus a small descriptor allowance. Recount intermediate extraction, variable shift implementation, rounding, register pressure and IMEM before adoption. This retains group adaptation at an explicitly priced extra instruction cost, while avoiding a VR4300 FPU loop over every group dot; it is an ablation, not the base family format.

### Norm, nonlinear, attention and KV contract

For the initial new checkpoint, retain small **CPU FP32 RMSNorm reductions** with epsilon 1e−5 and resident INT16 gamma (for example Q13, trained within its representable range). Requantize the normalized vector to the shared INT16 activation exponent. This is one reduction per norm, not one floating reconstruction per weight group. CPU float rounding and norm epsilon belong in the training/reference contract; changing them later requires another quality check. Depthwise conv uses resident INT16 coefficients with an explicit per-channel power-of-two scale; four products of bounded activation 8,191 and coefficient 32,767 fit signed32. Bias alignment/clamp follows the same projection rules.

Propose sigmoid logits Q8.8, clamped to [−8,8], with a 4,097-entry table `round(32767·sigmoid(j/256))`, j=−2,048…2,048. Gating uses that Q15 result; SiLU uses a signed32 product of the input code and the table result followed by a specified shift/round. F2/F3 bounded candidates use a matched tanh derived from the doubled-argument sigmoid with clipping. Exp/softplus and F1 decay/prep use separately tabulated, range-bounded functions; coefficient ranges, clipping and interpolation policy are trained. LUTs occupy the resident auxiliary allowance; no native BF16 operation or uncontrolled replacement with a polynomial is implied. These are proposed new-model numerics, not a bit-exact change to Falcon.

KV stores signed INT8 codes in [−127,127] and one positive INT16 Q15 mantissa per position/KV head for each of K and V, as counted in the ledger. Use a fixed learned exponent per layer/KV head for K and for V, retained in the small-parameter slab; per-position mantissas can vary. RoPE may initially use CPU FP32 sine/cosine values and arithmetic over the small Q/K vectors, followed by this quantization. Keep only a position/microbatch angle scratch table (up to ~8 KiB for 32 positions×32 angle pairs), counted inside activation scratch, with small resident frequencies; do not allocate a complete per-layer, full-context FP32 angle table. QAT must include that step and its context-position behavior.

Q·K on RSP uses query codes bounded by 8,191 and INT8 key codes: a 64-coordinate dot is at most **66,576,448**, fitting signed32. Normalize each score using its query scale, key mantissa/head exponent and 1/√64, then round to Q8.8; this is one scale operation per attention score. For a worked two-key example, corrected scores [0,0] have table exponentials [32,767,32,767]. Compute nonnegative integer probabilities by flooring `32767·E_i/ΣE`, then give the remaining integer mass to the maximum-score position (fixed tie order). The result is [16,384,16,383], with exact sum 32,767. General softmax subtracts the maximum and uses a Q15 exp table over [−16,0]; clipped tails and integer normalization are part of training. At 512 positions, ΣE≤16,776,704 and 32767·E≤1,073,676,289, so the normalization arithmetic fits unsigned32; division/reciprocal cost must be included in CPU budgets.

Before probability×V accumulation, convert each signed INT8 V code v and its mantissa m into a common-head signed16 staging code `Y=round(v·m/256)`, with scale 2^(head_exponent−7). |Y|≤16,256. Because probability codes are nonnegative and sum exactly 32,767, `|Σ P_iY_i|≤32767·16256 = 532,660,352`, fitting signed32 regardless of context length. This mass constraint matters: independently bounding every probability by 32,767 and adding 512 unrestricted products would not fit. Accumulate on RSP, shift/round by 15, align the resulting head exponent and feed the output projection. With V staging [8,192,−4,096] and the two probabilities above, the rounded result is **2,048**. Per-position scale conversion adds vector work; it must not quietly fall back to a CPU FPU loop over every value dimension. Attention overlays need their own ≤4 KiB scratch map and GQA reuse schedule; §7 traffic remains a minimum, not a promise of ideal reuse.

F3's small protected routers use **CPU integer arithmetic**, resident signed INT16 weights and INT16 activations: accumulate each width-384 dot in signed64, apply one row scale/exponent and round to a common INT32 score scale, then argmax with a fixed tie order. The worst dot is below 2^37 and its Q15-mantissa product below 2^52; blindly using an uninterrupted VMUDH chain for full-range INT16 router coefficients would overflow its shifted signed32 dot bound. Four/eight scores per layer give only 24,576/49,152 router products/token. Their actual scalar instruction cost belongs in the CPU service budget, and is omitted from RSP GEMV instruction counts (a negligible difference at the precision of §8). Router row-scale records are 256/512 B, resident within auxiliary memory and the 64 KiB container-descriptor allowance. Hard top-one routed weights normalize to unit mass; use a trained fixed 1/2 shared + 1/2 selected-expert output join, with matched down-projection initialization/scales. This prevents silently adding an unbudgeted many-expert softmax or changing a cache miss into a dropped expert.

### Symbolic projection and state examples

**Row-scaled INT2/INT4 projection.** Let q=[−2,1,0,−1], X=[1024,−512,256,512], x-scale=2⁻¹⁰, row mantissa=16,384, exponent=−1, so weight scale=1/4. INT2 stored codes are [0,3,2,1]; INT4 codes are [6,9,8,7]. RSP unpack→unsigned dot→offset correction gives D=−3,072. Multiplying by the Q15 mantissa and shifting by exponent yields output code Y=−768 at output scale 2⁻¹⁰, i.e. **−0.75**. Rounding is specified once after the 48-bit scale product; no CPU FP32 group loop is involved.

**Simple recurrent update used by F2/F3.** State and candidate use Q14, |S|,|U|≤16,383. Store g as Q15 in [0,32,767], and define r=32,767−g. Exact inference is `S'=sat16(round((rS+gU)/32768))`; its slight 1/32,768 damping is part of training. With S=8,192, U=−4,096, g=8,192, r=24,575, the rounded output is **5,120**, or 0.3125. VMULF then VMACF can implement the product/update when its documented rounding is matched, followed by output gating. For an INT2 model, U and gate logits come from INT2 or protected INT4 projections; the state arithmetic stays INT16.

**F1 Mamba update.** Preserve the structural recurrence `s'=a s + dt·x·B`, with learned A/dt and an output C contraction. Represent each eight-channel state tile with INT16 codes and a block exponent; use a conservative power-of-two bound M'≥aM+max|dt·x|·max|B|. The RSP coefficients r=aM/M' and c=(dt·x)·B_scale/M' are Q15, with a trained safety margin enforcing |r|+|c|≤1. Store B in normalized Q14/15 and C with |C_code|≤2,047, making a 32-term state·C dot fit signed INT32: 32×16,383×2,047 = 1,073,152,032. The output remains block floating so its magnitude need not fit Q14 immediately. For a one-coordinate example, r=24,576, c=4,096, S=8,192 and B=4,096 give S'=6,656; C=1,024 at scale 2⁻¹¹ gives a one-coordinate readout 0.203125 before block/output scale factors. This is a quantized student contract, not bit-exact Falcon recurrence.

**Gated DeltaNet optional numeric pilot.** Store normalized q/k as Q14, beta/decay as Q15, state as INT16 with a trained per-head block exponent. Compute the tile contraction p=S·k in signed32, decay it, form residual v−a p in signed32, then update and contract against q, requantizing state only after the update. In a 1×1 illustrative head, a=3/4, beta=1/2, k=q=1/2, S=1/2 and v=1/4: aS=3/8, aSk=3/16, residual=1/16, write=1/64, S'=25/64 and o=25/128. All values are dyadic; Q14 state code is 6,400 and output code 3,200. The full head's key normalization and operator-norm constraints, including quantized errors, still need proof and training. This scheme is outside the three primary budgeted models.

### Ternary: two-bit execution versus compressed storage

[BitNet b1.58](https://arxiv.org/abs/2504.12285) is evidence for trained ternary networks, not a free 1.58-bit N64 kernel or proven quality at this scale.

Straightforward execution uses two-bit codes `00=0,01=+1,10=−1,11=reserved`. Decode q as low_bit−high_bit, then integer MAC or masked ±activation. On RSP, masks, extraction, selects/carry handling and accumulation can cost as much as general INT2. For q=[−1,1,0,−1] and the projection example's X/scale, D=−2,048 and output Y=−512, or −0.5. Its recurrent state update uses the same fixed-point recurrence just described; ternary storage does not require ternary state.

Compressed storage can encode five trits per byte: `b=Σ(trit_i+1)·3^i`, 0≤b≤242. This is fixed 1.6 bits/trit before row/tile metadata and tails. A 64-column group needs 13 bytes/row, or 1.625 bits/weight, not the ideal log₂3 exactly. A 256-entry lookup can produce five two-bit codes (10 bits) for CPU expansion. RSP has no vector gather/table lookup or scalar divide; expansion on VR4300 consumes instructions, writes an intermediate two-bit stream, and adds another dependency. A hypothesized 20–40 CPU cycles per five-weight byte is 4–8 cycles/weight: at 40M weights, **1.7–3.4 s CPU service**, before RSP work. This is a modeled caution, not a measured decoder. It must beat a physical throughput pilot before adoption. Fixed two-bit ternary is the executable baseline; entropy-coded trits are only an archival/ROM-capacity option initially.

### Stability and training the exact kernel

Use FP32 optimizer/master parameters and BF16 matrix arithmetic for training convenience, but forward fake quantization must emulate the actual pack's codebook, tile exponent, mantissa rounding, accumulation segmentation, residual alignment, saturation and LUTs. N64 performs no BF16 arithmetic. Teacher logits must be computed from the teacher checkpoint independently of student quantizer state.

Train bounded candidates/gates, transition constraints, clipping scales and recurrent quantization noise. Unroll 64, then 128/256 and 512+ tokens with state quantization at **every token**, including across training chunks. Include free-running continuation and long-horizon state drift metrics. For diagonal recurrence, bound `|e_T|≤a^T|e_0|+δ(1−a^T)/(1−a)`; near-one gates make small biased rounding dangerous. Evaluate minimum-leak choices rather than silently clipping memory horizons. For F1, train the exponent/bound updates themselves, not merely an FP32 scan with fake-quantized outputs.

If INT16 state loses long-range quality, F2/F3 can afford INT32 state cheaply (only another 23,040/18,432 B). Use an explicit two-half integer kernel and recount cycles; do not move to a CPU FPU per-state update by assumption. F1 INT32 adds 393,216 B and may require less KV/residency to retain safety margin. All overflow and saturation behavior must have integer-reference tests in the later implementation phase.

## 7. Three fully specified model families

All families retain the 32,768 Falcon tokenizer, untie input embeddings from the output head, use rank 128, no output-logit bias, and INT8 KV with one INT16 scale per KV head per position for K and V. Context 512 is the common budget point. Stored input embeddings are INT4; the complete V factor is resident; U is streamed. Small tensors are resident INT16. Code executable/OS storage is not included in learned parameter counts.

### F1: Falcon-derived student

Dimensions: 12 layers; hidden 512; FFN 512; parallel attention/Mamba in all 12 layers. Attention 8Q/2KV×64. Mamba inner 512 = 16 heads×32, N=32, one B/C group, conv width 576/kernel 4. Input projection 1,104×512 = z512+x512+B32+C32+dt16. Head U128×512, V32,768×128. All dense matrices INT4.

| F1 tensor category | Count | Parameters | Packed codes | Row metadata |
|---|---|---:|---:|---:|
| Mamba input | 12×1,104×512 | 6,782,976 | 3,391,488 B | 52,992 B |
| Mamba output | 12×512×512 | 3,145,728 | 1,572,864 B | 24,576 B |
| Q/K/V/O | 12×(512+128+128+512)×512 | 7,864,320 | 3,932,160 B | 61,440 B |
| Gate/up/down | 12×3×512×512 | 9,437,184 | 4,718,592 B | 73,728 B |
| Head U/V | 128×512 + 32,768×128 | 4,259,840 | 2,129,920 B | 131,584 B |
| Input embeddings | 32,768×512 | 16,777,216 | 8,388,608 B | 131,072 B + 393,216 B row alignment |
| Small parameters | 12×3,952+512 | 47,936 | 95,872 B INT16 | fixed format/resident |
| **Unique learned total** | | **48,315,200** | | |

Active matrix MACs = **31,490,048/token**; the input embedding is a lookup, not another dense MAC. Body+head matrix payload = **16,089,344 B**, of which 344,320 B is metadata. Subtract resident V=2,228,224 B and add the 272 B input row: **13,861,392 B/token**, plus small token display/descriptor transfers, conservatively below another few KiB. Stored model container with tokenizer and a 64 KiB header/descriptor allowance = **25,481,755 B**. Add a separate 1 MiB executable/assets allowance for a planned ROM size about **26.53 MB**; the actual compiled ROM size is unknown.

State: 393,216 B SSM, 41,472 B conv history, and a small tile-exponent ledger. KV at 512: 1,572,864 B codes + 49,152 B scales. Minimum mutable state R/W/read/append per generated token = **2,494,560 B**, excluding activations, output vectors and repeated KV reads if the implementation cannot reuse GQA KV heads. Attention adds **6,291,456 MACs** at context 512; recurrence adds roughly 12×512×32×3 = **589,824** state update/readout products; conv adds 27,648 MACs, plus gating.

Transfer plan: keep width-512 embeddings/norms/QKVO directly; select 12 depth positions, for example [0,2,4,6,8,10,13,15,17,19,21,23], followed by recovery rather than asserting this is the optimal subset. Select 16 complete Mamba heads, matching z/x/dt rows and output columns; select 32 matched B/C state coordinates; preserve corresponding A/D/dt/conv slices. Select FFN neurons with matched gate/up rows and down columns. Module-aware slices matter: truncating the first 1,104 input rows is wrong. New head factors need SVD or learned regression initialization and end-to-end retraining; changed scale/state constraints require QAT. If a mixed low-rank state basis is learned, it requires new projection initialization rather than pretending coordinate slicing is exact.

A 512-token KV cap means the checkpoint's nominal 262K context is not retained. Initially train/evaluate full attention through 512. A sliding-window variant requires separate training; the SSM can carry summaries beyond the window, but exact retrieval is not guaranteed. Failure reason: 12-layer recovery or rank-128 logits may discard too much knowledge despite intact residual width.

### F2: native dense/recurrent hybrid

Dimensions: hidden 384, depth 20, FFN 768. Block pattern `[R,R,R,A]` repeated five times. R expands to 768; three input projections produce candidate, update gate and output gate; depthwise kernel-4 conv on the candidate; output 768→384. The bounded convex recurrence stores one scalar per expanded channel. A uses 6Q/1KV×64 and ordinary RoPE softmax attention. All FFN matrices INT2, recurrent/attention/head matrices INT4. Recurrent input biases, conv biases/weights and RMSNorms are INT16 resident.

| F2 category | Parameters | Code bytes | Metadata |
|---|---:|---:|---:|
| R input/output, 15×(3×768×384 + 384×768) | 17,694,720 | 8,847,360 B INT4 | 161,280 B |
| A QKV/O, 5×(512×384+384×384) | 1,720,320 | 860,160 B INT4 | 17,920 B |
| FFNs, 20×3×384×768 | 17,694,720 | 4,423,680 B INT2 | 153,600 B |
| U/V head | 4,243,456 | 2,121,728 B INT4 | 131,584 B |
| Input embedding | 12,582,912 | 6,291,456 B INT4 | 131,072 B + 393,216 B alignment |
| Norm/conv/bias parameters | 107,904 | 215,808 B INT16 | resident |
| **Unique learned total** | **54,044,032** | | |

Active matrix MACs = **41,353,216/token**. Active matrix payload = **16,717,312 B**, metadata 464,384 B; issued bytes after pinning V and adding input row = **14,489,296 B/token**. Model container allowance = **24,132,507 B**; planned ROM with 1 MiB code/assets reserve about **25.18 MB**. A fully INT4 ablation would issue **18,912,976 B/token**, already beyond the prudent provisional-rate budget; a fully INT2 body would issue about **9.64 MB/token**, with much greater quality risk. Do not claim either ablation's quality in advance.

Main recurrence state = 23,040 B; conv history = 69,120 B. KV at 512 = 327,680 B codes + 10,240 B scales. Minimum mutable-state traffic = **522,900 B/token**. Attention adds **1,966,080 MACs**; conv 46,080 MACs; recurrence has 23,040 update products plus output gating, with no large matrix-state scan. Recurrent projection biases are included in the 107,904 small parameters; omission would make the parameter count inconsistent.

There is no directly transferable width-384 diagonal recurrent checkpoint identified here. Initialize embeddings/attention/FFNs by structured Falcon slicing or learned regression where shapes permit, but treat the recurrence and cross-width adapters as newly trained. The three-projection gated recurrence is not Mamba2 with a different packing flag. A teacher/student hidden adapter can aid training, but is removed before inference unless explicitly budgeted.

At context 1,024, KV doubles to ~0.645 MiB and attention MACs double; recurrent/conv state stays fixed. This family has enough allocation room for 1K context, more pinning or INT32 recurrent states, but its nominal one-second ranges use context 512. Failure reason: tiny diagonal state can forget entity bindings/copy tasks and lose long-form coherence even when throughput is good. A matched Gated DeltaNet substitution is a sensible quality-focused follow-up.

### F3: trained sparse expert hybrid

Dimensions: hidden 384, depth 16, `[R,R,R,A]` repeated four times: 12 F2-style recurrent blocks, four attention blocks (6Q/1KV×64). Every block has one width-256 shared SwiGLU expert and four independent width-256 routed SwiGLU experts, top-one active. Resident INT16 router is 384→4. All active expert/mixer/head matrices INT4. Rank-128 head and independent INT4 input embeddings.

| F3 category | Stored parameters | Active parameters/token | Stored packed bytes |
|---|---:|---:|---:|
| R projections | 14,155,776 | 14,155,776 | 7,206,912 |
| A projections | 1,376,256 | 1,376,256 | 702,464 |
| Shared experts | 4,718,592 | 4,718,592 | 2,416,640 |
| Four routed experts/block | 18,874,368 | 4,718,592 | 9,666,560 |
| INT16 routers | 24,576 | 24,576 | 49,152 |
| U/V head | 4,243,456 | 4,243,456 | 2,253,312 |
| Input embedding | 12,582,912 | one row lookup | 6,815,744 |
| Norm/conv/bias | 86,400 | resident small work | 172,800 |
| **Unique learned total** | **56,062,336** | **29,237,248 matrix MACs** | |

Matrix payload excluding resident INT16 routers is **22,245,888 B stored**, metadata 561,664 B; selected shared+routed/mixer/head payload is **14,995,968 B/token**, metadata 389,632 B. Subtract pinned V and add a 208 B embedding row: **12,767,952 B issued/token**. Stored model container allowance = **29,667,227 B**; planned ROM plus 1 MiB assets/code reserve about **30.72 MB**. Descriptor offsets must allow all experts without consuming PI bytes for unused expert records.

Recurrence = 18,432 B; conv history = 55,296 B. KV at 512 = 262,144 B codes + 8,192 B scales. Minimum state traffic = **418,320 B/token**. Attention adds **1,572,864 MACs**; conv 36,864 MACs. Routers add 24,576 MACs plus 16 four-way selections and descriptor publications. Never skip router training because its arithmetic is small: its decisions control the network.

Training may initialize every expert by partitioning/reconstructing a larger FFN and then specializing with teacher supervision. Router is fresh, with initially soft routing annealed to hard top-one; use an always-on shared expert and coverage losses for rare tokens/domains. All four experts must receive sufficient data. Failure reason: collapse to one expert, unstable quantized score ties, or quality recovery requiring top-two routing can destroy the stream budget. Extra expert ROM capacity is not equivalent to extra useful capacity if utilization is poor.

**Eight-expert capacity variant:** keep every other dimension and one active routed expert unchanged; increase routed experts from four to eight and router output width from four to eight. Routed stored weights rise to 37,748,736, INT16 router weights to 49,152, and total learned parameters to **74,961,280**. Stored container allowance becomes **39,382,939 B**, or **40,431,515 B** including the 1 MiB code/assets reserve, within the project's [official 64 MiB cartridge SDRAM](https://summercart64.dev/features.html). Active matrix MACs become **29,261,824** (only 24,576 extra router MACs); selected weight issuance remains **12,767,952 B/token**, excluding unchanged minor reads. State/attention work is unchanged; RDRAM adds 49,152 B of routers, making the baseline reservation ~6.274 MiB before optional pins. Physical total timing remains modeled/unknown; a larger score comparison and more varied random addresses need scheduling checks. At a balanced 50M-token pilot, each expert receives roughly 6.25M positions/layer instead of 12.5M with four experts. Count sparse optimizer coverage and load balance, and do not claim that added stored parameters automatically improve language quality.

**24 MB/s quality-first branches:** F2 with all INT4 FFNs issues **18,912,976 B/token**, PI floor 0.788 s at 24 MB/s (1.022 s at 18.5). It may reduce unpack instructions and avoid INT2 quality damage, but has limited latency margin. A 16-layer F1 uses the same width/inner/state/FFN/head dimensions, **40,566,784 active matrix weights** and **18,470,672 B/token**: floors 0.998/0.770/0.513 s. Its context-512 ledger exceeds 8 MiB; context 256 gives 0.500 MiB SSM, 0.052734 MiB conv, and 1.03125 MiB KV/scales, bringing reservation to ~7.31 MiB. Retaining 512 would need a separate allocation change. Extra depth is a plausible quality fallback, not a free one-second speed claim; its compute and long-form/context behavior must pass the same gates.

## 8. Allocation, instruction and latency budgets

### Explicit RDRAM allocation ledger

These are **planned upper allocations**, not current heap measurements. A future linker/map/allocator audit must establish nonoverlap, including fixed-address rings. Two 320×240×16-bit framebuffers need 307,200 B (~0.293 MiB); they are included within the 1.25 MiB runtime reservation. Do not reserve a ring outside the heap and then assume `heap_used` accounts for it.

| Allocation (MiB) | F1 | F2 | F3 |
|---|---:|---:|---:|
| Code/runtime/OS/stack, two framebuffers, VI/audio | 1.250 | 1.250 | 1.250 |
| PI ring, e.g. eight 64 KiB slots | 0.500 | 0.500 | 0.500 |
| Activations/prefill scratch, up to 32 positions | 0.500 | 0.500 | 0.500 |
| Tokenizer/display tables/offsets | 0.350 | 0.350 | 0.350 |
| Logits/selection scratch | 0.125 | 0.125 | 0.125 |
| Small tensors, scales, descriptors, LUTs | 0.125 | 0.250 | 0.250 |
| Resident V factor, exact | 2.125 | 2.125 | 2.125 |
| Router INT16 slab, exact | 0 | 0 | 0.046875 |
| Main recurrent state | 0.375 | 0.021973 | 0.017578 |
| Conv history | 0.039551 | 0.065918 | 0.052734 |
| Recurrent exponent/guard ledger reservation | 0.002 | 0.002 | 0.002 |
| KV codes + scales at 512 | 1.546875 | 0.322266 | 0.257813 |
| Safety/allocator/cache-alignment margin | 0.750 | 0.750 | 0.750 |
| **Total reserved** | **7.688** | **6.262** | **6.227** |
| **Unassigned additional room** | **0.312** | **1.738** | **1.773** |

The resident head saves cartridge bytes but is read by SP DMA and computed every token. F1 cannot casually pin another 2 MB or double KV under this ledger. F2/F3 may use their spare memory for larger KV or block residency only after checking peak prefill allocation. Full speculation rollback includes convolution, exponent and KV append state, not only the primary SSM array. New small-state families reopen speculation feasibility, but acceptance must be measured and verification cost counted per position.

SP weight/code input traffic per token is approximately the **active packed matrix payload** (16.09/16.72/15.00 MB), plus modest activation/parameter loads if full input vectors are retained in DMEM. PI ring writes are 13.86/14.49/12.77 MB. These are distinct passes through RDRAM. KV/recurrent traffic in §7 is a minimum; attention that reloads shared KV for each query-head group can multiply reads. Code/metadata LQV loads, activation broadcast/reload, output SQV and overlay saved state also consume DMEM ports and cycles. The proposed tile format avoids multi-megabyte external per-group dot buffers, but does not make RDRAM traffic zero.

### RSP and CPU service assumptions

| Modeled compute quantity, context 512 | F1 | F2 | F3 |
|---|---:|---:|---:|
| Matrix MACs/token | 31.49M | 41.35M | 29.24M |
| Bare vector MAC instructions, matrices/8 | 3.94M | 5.17M | 3.65M |
| Matrix load/unpack/MAC/partial/scale vector instructions | ~13.8–19.7M | ~19.2–29.2M | ~12.8–18.3M |
| Additional attention MACs | 6.29M | 1.97M | 1.57M |
| Aggregate RSP service, with state/attention/SP/control | ~0.38–0.60 s | ~0.40–0.70 s | ~0.30–0.52 s |
| CPU scalar/LUT/norm/queue work | ~0.12–0.26 s | ~0.10–0.19 s | ~0.12–0.21 s |
| Corresponding CPU cycle budget | ~11–24M | ~9–18M | ~11–20M |
| Exposed compute dependency envelope C | ~0.56–0.86 s | ~0.54–0.89 s | ~0.42–0.70 s |
| Additional transfer/terminal/setup bubbles Δ | ~0.10–0.22 s | ~0.10–0.22 s | ~0.16–0.30 s |

C includes the serial joins and terminal head but permits justified overlap of CPU prep and RSP work; it is not the sum of isolated peak claims. Δ represents fill/drain and dependencies not hidden by the main service envelope. Some components can move between C and Δ in a trace; avoid charging them twice. These ranges are deliberately less precise than byte counts. A fused epilogue, RSP integer attention dot/value work, and legal tile prefetch are necessary assumptions. Retaining the existing scalar FPU attention loops at context 512 could exceed these CPU budgets and invalidate the one-second ranges.

The output head still performs ~4.19M V MACs plus U, typically tens of milliseconds of RSP service under the above efficiency range. Full evaluation preserves rare-token opportunity; no shortlist acceptance assumption is needed. Greedy selection is cheaper than storing all logits; temperature/top-k sampling requires a separately trained/matched logit-scale policy and its own CPU cost.

### Sensitivity to sustained PI rate

Planning approximation: `T ≈ max(B/R,C)+Δ`, with the event dependencies and efficiency assumptions above. It is an overlap-dependent envelope, not a physical-console forecast.

| Family | PI-only floor @18.5 / 24 / 36 MB/s | Modeled total @18.5 | @24 | @36 |
|---|---|---|---|---|
| F1 | 0.749 / 0.578 / 0.385 s | **~0.85–1.1 s** | ~0.7–1.1 s | ~0.65–1.1 s |
| F2 | 0.783 / 0.604 / 0.402 s | **~0.88–1.1 s** | ~0.7–1.1 s | ~0.65–1.1 s |
| F3 | 0.690 / 0.532 / 0.355 s | **~0.85–1.0 s** | ~0.7–1.0 s | ~0.6–1.0 s |

The lower ends require good overlap and no hidden normalization/attention bottleneck. With poor overlap, PI+compute alone is about **1.1–1.7 s** across these families/rates, plus setup; a provisional-rate implementation could be around 1.4–1.8 s. F3's apparent best range does not warrant preferring its higher training risk. At 18.5 MB/s, every extra MB of unhidden transfer adds ~54 ms; a tokenizer increasing tokens per word by 20% can erase a nominal 15% token-latency gain.

For F1 at 16 layers with otherwise identical dimensions/head, issued bytes are about **18.47 MB/token** and the PI floor is ~0.999 s at 18.5 MB/s. Nonzero bubbles make exactly one second implausible there; it remains a sensible 1.2–1.6 s fallback if its quality is materially better. For full Falcon, the limiting equation remains `T≥49.77/R`: no compute optimization can overcome the 2.69 s floor at the provisional rate.

### Prefill and first-token behavior

Layer-major prompt batching can stream each body slab once per prompt microbatch, while GEMV work scales with prompt positions. For P prompt tokens, matrix body MACs are P×27.23M (F1), P×37.11M (F2), and approximately P×24.99M (F3; chosen expert unions can increase prefill streaming). Only the final prompt position needs the head for ordinary first-token generation. Recurrence is sequential within each layer; training's chunkwise parallel scan does not make N64 decode parallel.

At P=32, body arithmetic alone is ~0.87B / 1.19B / 0.80B MACs; no subsecond first-token promise follows from one-second decode. Batch GEMV can amortize unpacking/DMAs only with a separate multi-activation kernel and its DMEM/accumulator budget. F3 must group prompt positions by selected expert or read a larger union of experts. Attention prefill over P positions is quadratic until a trained window limit, so long prompts need explicit latency reporting. Large prompts use repeated ≤32-position microbatches, with state/KV correctly carried; this rereads weights per microbatch. All prefill speed results are unknown.

## 9. Feasible local training program

### Routes A/B/C

| Route | Starting assets and gaps | Arithmetic examples | Assessment |
|---|---|---|---|
| A: full Falcon PTQ/QAT | Official BF16 Instruct at `e638...`; Base at `7994372e93b62822ae25f8bfb19f653649cea3a3`, both 91,131,072 parameters. Existing export/integer decoder, but no matched full-model row-scale/state/LUT QAT trainer identified | 50M tokens: 2.73×10¹⁶ FLOPs; 500M: 2.73×10¹⁷; 2B: 1.09×10¹⁸ via 6PN | Cheapest quality reference. Plain INT4→INT2 remains too many bytes/operations for provisional one second; use as a control or head/numeric pilot |
| B: Falcon surgery + recovery/distillation | F1 transferred modules; new factor head/quantizer; prune mapping, teacher alignment and long-horizon scan training must be implemented | 48.315M nominal P: 50M tokens 1.45×10¹⁶; 500M 1.45×10¹⁷; 2B 5.80×10¹⁷ | **Recommended first full student**. Use 50M pilot then 0.5–2B only if recovery curves justify it |
| C: new architecture with teacher supervision | F2/F3 require new model/train code; existing MLX miniature trainer is useful scaffolding, not a mature Falcon/GDN QAT trainer | F2 nominal 54.044M: 500M tokens 1.62×10¹⁷; 2B 6.49×10¹⁷; 10B 3.24×10¹⁸ | Feasible capacity-wise locally; expensive uncertainty in sample efficiency and kernel-faithful training |

6PN is a rough dense forward/backward estimate. It overcounts input lookup embeddings as dense multiplication in untied students and overcounts inactive experts if P is unique stored parameters. It undercounts hybrid scan algorithms, attention's sequence-length term, quantizer/LUT operations, optimizer, teacher forward passes, data generation and low utilization. For F3, 6×29.24M active matrix parameters×N is a better first arithmetic term than 6×56.06M×N, but optimizer/storage still cover all unique weights. Shared-block training pays repeated computation even though P_unique is small.

On-the-fly Falcon teacher inference adds approximately 2×90.997M matrix parameters×N FLOPs plus hybrid/context work: at 500M tokens, ~9.10×10¹⁶ extra FLOPs. Larger teachers are much more expensive. Do not cache all BF16 logits: 500M×32,768×2 B is **32.77 TB**. Top-64 IDs/probabilities at four bytes per candidate are ~128 GB for 500M positions; include residual probability mass or acknowledge truncated KL bias. Co-resident small teacher inference or selected-position KL is often simpler.

Student optimizer/master/gradient memory at a conservative 16 B/unique parameter is ~0.77 GB for F1, 0.86 GB for F2, 0.90 GB for F3 and 1.46 GB for Falcon, before activations, logits and workspace. These models do not need memory pooling. Batch×sequence logits can dominate: 4,096 positions×32,768×BF16 is ~268 MB for one dense logits tensor, multiplied by autograd/teacher intermediates. Use microbatches, gradient accumulation, checkpointing and chunked/fused loss; sequence-512/1024 pilots should fit one 24 GB GPU, but the precise implementation must be checked.

Wall time must come from **measured training tokens/sec including teacher and QAT**, not advertised tensor-core peaks. Use `time=N/r`. Illustratively, 500M tokens take 27.8 h at 5,000 tokens/s or 6.9 h at 20,000 tokens/s; neither rate was measured or promised. A later 1–5M-token timed training pilot, after compilation/warmup, should calibrate sustained utilization, batch limits, checkpoint overhead and teacher cost before choosing a billion-token run.

### Using the available machines

- **One RTX 4090:** preferred single-device student/QAT baseline. The small 90M teacher can usually co-reside. This avoids distributed complexity and gives a clean throughput pilot.
- **Two RTX 3090s:** each has its own 24 GB allocation. NVLink can help communication in supported distributed code; it does not automatically create one 48 GB tensor allocation. Try DDP for larger effective batches or, often more usefully, two independent recovery seeds/ablations. Use explicit FSDP/tensor parallelism only if a stronger teacher really requires it. Do not place the 4090 in their NVLink pair. [NVIDIA RTX 3090 specifications](https://www.nvidia.com/en-eu/geforce/graphics-cards/30-series/rtx-3090/); [RTX 4090 specifications explicitly list NVLink: No](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/).
- **M2 Ultra / 192 GB:** useful for data preparation, checkpoint inspection, integer-reference development and larger quantized teacher inference, subject to actual supported operators. Do not assume CUDA Mamba/FLA custom kernels port to MLX or MPS unchanged. Existing MLX miniature training supports preliminary topology checks, but its throughput does not predict CUDA training or physical N64 inference.
- Avoid synchronous heterogeneous DDP across the 4090 and 3090s as a default; uneven device speed and links can idle the fast device. Decouple data generation, independent experiments and student training instead. No datacenter is required for these parameter sizes, but local wall time at the desired data quality remains an empirical constraint.

### Available checkpoints, data and license review

The two official Tiny-90M BF16 checkpoints above were confirmed through small official API metadata responses; no weights were fetched. Official Falcon training/fine-tuning interfaces and upstream Mamba implementations can be reused, but the exact new integer-state/row-scale training recipe is a gap. For larger-teacher generation, a locally runnable 1–7B instruction model or a larger quantized model on the M2 is an optional resource; select it after quality and license review rather than assuming the 90M teacher can supply correct reasoning. Teacher-generated examples are training data, not benchmark ground truth.

The pinned local manifest provides official configurations/metadata for SmolLM2, LFM2.5, Granite and Qwen; MobileLLM/MobileMoE/Gemma config access is gated in that snapshot. Published larger BF16 or quantized checkpoints are design references, not permission to infer an accessible matching 30–50M native checkpoint. Review Falcon's **Falcon LLM license**, MobileMoE's noncommercial research license, other model terms, generated-data terms and actual constituent dataset rights before redistribution. Apache-licensed training code does not settle checkpoint/data rights.

Suitable corpus starting points are [SmolLM Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) and [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), with carefully selected educational English, narrative/procedural text, code/math where useful, and deduplication. For instructions, [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) is explicitly aimed at small models; supplement with human-verifiable formatting, extraction, short reading and simple reasoning tasks. Dataset cards/constituent rights need review rather than treating an aggregate as universally redistributable. Hold out documents and task templates before teacher generation; remove evaluation contamination and near duplicates.

### Staged curriculum and ablations

1. **Head/numeric isolation:** freeze most Falcon weights, train rank-128 and rank-256 heads against teacher logits and real LM targets on 5–20M tokens. Inspect held-out conditional rare-token behavior, not just average reconstruction. Separately compare current affine pack, row/tile INT4 QAT and state quantization. This is cheaper than shrinking everything at once.
2. **F1 structural recovery:** begin BF16/FP32 optimization with transferred slices; LM continuation on curated English plus teacher-logit KL and depth-aligned hidden matching. Use an adapter when dimensions differ; do not force unrelated recurrent coordinates to match without a basis map. Recover each dimension reduction separately before combining. A 50M-token pilot provides recovery-curve evidence, not a finished model.
3. **Instruction recovery:** mix vetted instruction/answer pairs, ground-truth extraction/formatting and teacher sequences; add a stronger teacher for correctly verified explanations/reasoning if it improves quality. Keep ordinary LM/narrative text so narrow SFT does not destroy continuation coherence. Avoid relying entirely on the historically inaccurate 90M teacher.
4. **Kernel-faithful QAT:** anneal to the actual row/tile exponent format, matched INT16 state, activation clipping and LUTs. For F2, compare INT4 versus INT2 FFNs; protect recurrent/attention/head tensors until their own ablations pass. For F3, stabilize routing in higher precision before quantizing scores and annealing top-one selection.
5. **Long-horizon continuation:** quantize recurrent state on every position, carry it across chunks, and mix 64/128/256/512-token contexts and continuations. State/hidden matching is an auxiliary loss, never a substitute for task success and true-token LM loss. Evaluate greedy and modest-temperature behavior; measure free-running degeneration.
6. **Scale survivors only:** choose a 0.5–2B-token recovery budget using pilot curves and measured tokens/sec. At least two seeds for the final topology comparison; report confidence intervals. Entirely from-scratch 5–10B+ training is justified only if a matched new topology consistently beats recovered F1 at equal training effort and packed latency, or transfer demonstrably traps it in a worse solution. Published trillions-token recipes are not a feasible local default.

The role of losses differs: full-vocabulary teacher KL transfers conditional preferences; selected-token/top-k KL is cheaper but misses tail mass; hidden matching helps width/depth transfer; state matching needs a compatible state basis; real-text LM targets resist teacher errors; task instruction targets drive usefulness; exact QAT trains hardware arithmetic. Ablate each rather than bundling them and attributing success to the architecture.

## 10. Quality and decision gates

The new models may output different tokens. Keep Falcon greedy agreement only as a diagnostic. Publish the original bit-exact reference unchanged, and compare students as separate checkpoints with pack/config/data hashes.

Required held-out evidence:

- Next-token loss on several disjoint English domains, including narrative, educational text and instructions. Use the same tokenizer initially; compare bits/UTF-8 byte when tokenizer changes. Evaluate actual integer-contract forward passes, not only BF16 training weights.
- Independent task families: deterministic instruction formatting/count constraints; reading/extraction; factual QA with verified answers; commonsense choices such as PIQA/ARC-Easy/BoolQ subsets; simple arithmetic and multi-step reasoning with executable/verified answers; names/dates/numbers and rare-word copying. Keep each task/domain score, not only a blended number.
- 64-, 128- and 256-token free continuations with blind human review and measurable unfinished-topic, contradiction, syntax, repetitive n-gram and loop rates. Include prompt lengths 32/128/512 and generated positions past 64. Long-form quality must not be inferred from 24-token agreement.
- Rare-token frequency-stratified loss, named-entity exact-match/copy, numeric/date accuracy, byte fallback and output-head rank/hierarchy candidate recall. A fast head that suppresses rare entities fails even if overall loss barely moves.
- Report seconds/token, seconds/Unicode character, seconds/UTF-8 byte and seconds/defined word, plus time to first token, answer length, total time per successful task and successful tasks/minute. Tokenizer changes cannot game these metrics.

Proposed preregistered gates, subject to user acceptance before later execution: INT4/QAT loss penalty ≤0.1 nats/token versus the same student's high-precision model; student mean loss no more than ~0.25 nats/token worse than Falcon on the aligned holdouts; preserve ≥90% of baseline task success per major domain while also meeting absolute utility floors (e.g. ≥80% deterministic instruction constraints and ≥95% simple extraction/copy). Require no material long-form regression in blind review, no large rare-entity deficit, and repeated-loop rate no more than baseline+2 percentage points. These are **targets**, not measured scores or promises that a 50M student can meet them. Where Falcon's baseline is poor, relative retention is insufficient; set absolute task thresholds with real ground truth. Use adequate samples and uncertainty intervals before accepting a few-point difference.

If no model meets the quality gate and physical latency gate, report the Pareto frontier and relax latency or task scope transparently. Do not call a syntactically fluent student a general instruction model solely because it is fast.

## 11. Research stages and proposed experiment matrix — not executed

| Stage | Later work | Go/no-go evidence |
|---|---|---|
| 0: analytical audit | Freeze provenance; exact tensor/pack/issued/state ledger; source/hardware corrections; head spectra and dependency analysis | A model container under ROM limits; reserved RDRAM ≤8 MiB with ≥0.75 MiB margin; ≤15 MB issued at provisional rate, or a clear alternative target |
| 1: smallest training pilots | Head ranks, one structural shrink at a time, 5–20M head and 50M recovery pilots; timed training calibration | Recoverable loss/task curves, acceptable rare-token behavior, local runtime/resource budget; discard a head/topology that cannot recover |
| 2: matched topology comparison | F1/F2/F3 and immediate sharing, equal token/compute budgets; integer-contract emulation | Quality gates, stable 64–256-token continuation and recurrent state; route/load balance where applicable |
| 3: numerical/format proof | Exact scalar integer reference; accumulator bounds; round/saturate/LUT contract; static DMEM/register/IMEM layout | Zero unexplained overflows; measured clipping compatible with QAT; ≤4 KiB memories including queue; no hidden CPU per-group reconstruction |
| 4: smallest kernel pilots | Only surviving pack formats; full-vector staging, fused scaling, recurrence/attention, overlay transitions | Physical MAC/DMEM/SP-DMA throughput supports ≤0.6–0.7 s RSP service and CPU ≤~0.2 s; actual issue-byte ledger matches model |
| 5: end-to-end physical console | SummerCart64 at validated timings, concurrent VI/CPU/RSP, multiple prompts/context positions; power-cycle repeatability | Median near 1 s and bounded p95; complete quality/seconds-per-word/task-success evidence; no data corruption or allocation collisions |

No later stage should be begun merely because a paper reports good perplexity or a generic GPU speedup.

| Proposed experiment | Variants | Main measurement / purpose |
|---|---|---|
| E1: head rank | tied full / untied full / ranks 256,128 | Loss, rare entities, conditional logit KL; isolate rank bottleneck |
| E2: Falcon depth | 24/16/12; equal recovery tokens | Recoverable quality vs issued bytes; one-dimension surgery |
| E3: inner/state/FFN | Mamba 768→512; N64→32; FFN768→512 separately/composed | Transfer sensitivity and recurrent stability |
| E4: scale format | affine g64 / row mantissa / eight-row exponent / group exponent | Exact QAT loss and RSP normalization instructions |
| E5: precision | INT4 all / INT2 FFN / INT2 selected mixer / fixed-slot ternary | Actual byte+kernel-cycle+quality frontier |
| E6: recurrent state | INT16 Q14 / block exponents / INT32 guard; 64–1,024 positions | Saturation, norm drift, copying/retrieval and continuation |
| E7: mixer | diagonal / reduced Mamba2 / small GDN | Equal packed bytes/training tokens; compare associative-memory success |
| E8: sharing | independent blocks / immediate repeated blocks / non-adjacent reuse | Count repeated cycles, unique capacity, actual residency benefit |
| E9: experts | top-one + shared / top-two / dense FFN | Router quality/load, rare-domain success, descriptor bubbles |
| E9b: Colibrì-style placement | no cache / eight shared pins / routed pins / per-layer retained slots / global LRU | Exact IDs; cold/warm held-out workloads; actual bytes saved; expose cyclic thrashing |
| E9c: predictive reads and capacity | prefetch off/on with exact routes; four/eight experts; rank-64 expert ablation | Useful/wasted PI bytes, bubble reduction, training coverage, quality at matched effort |
| E10: tokenizer | Falcon / independently trained 16K,8K | Held-out chars/words per token, bits/byte, seconds/successful answer |
| E11: teacher/curriculum | LM only / Falcon KL / stronger vetted sequences / hidden+state losses | Isolate knowledge transfer and teacher-error propagation |
| E12: PI and contention | 16–256 KiB sequential/random; idle vs concurrent RSP/CPU/VI | Physical sustained bandwidth, setup, alignment and overlap |
| E13: RSP kernel | existing INT4 / row-scaled INT4 / INT2 / ternary; fused/separate normalization | Physical vector cycles, SP DMA, DMEM ports, overlay costs |
| E14: end-to-end | 18.5/24/36 modeled scenarios; actual validated console timings; ctx32/128/512 | Measured critical path, bytes issued/completed/discarded, p50/p95 |

Only analyses and source reads for Stage 0 were performed in this assignment. Even head singular-value or training-throughput measurements are proposals for later work, not results here.

## 12. Ares uncertainty and physical measurements required

No conclusion here is sent to or substitutes for the separate Ares accuracy investigation. Its results may materially change bandwidth and compute estimates. Ares guest Count units are internally convertible to seconds, but that conversion does not validate the emulator's PI/SP/RDRAM contention timing against a physical console.

Before promising one second, measure on real N64 + the actual SummerCart64:

1. Sustained **issued-byte** throughput for legal sequential and random transfers at the selected pulse/release settings, including page boundaries, alignments, descriptor gaps and small input/token reads. Validate data integrity and timing safety before using aggressive settings.
2. PI DMA initiation/completion timestamps and idle gaps under simultaneous RSP SP-DMA, CPU reads/writes and VI framebuffer refresh. Isolated raw bandwidth is not the decode bandwidth.
3. RSP cycle/elapsed timing for exact surviving INT4/INT2 unpack, accumulators, fused row-scale normalization, state update, attention and DMA layouts. Compare scalar/vector dual issue and load hazards with the official guide.
4. RDRAM/SP bandwidth and arbitration, device/bank placement effects, cache flush/invalidate costs, and worst ring-slot ownership/interrupt timing. Do not assume address partitioning eliminates all contention.
5. CPU costs for norms/LUTs, router publication, residual exponent alignment, sampling and state-bound management; code and data cache miss behavior with the verified 8 KiB D-cache.
6. Actual maximum live allocations during prefill/decode, including linker sections, runtime, stack, framebuffers, fixed-address buffers, scratch and allocator fragmentation.
7. Terminal head compute and logits scale/range; recurrence error/saturation beyond 64 tokens; attention cost growth with actual context.
8. End-to-end p50/p95 at several decode positions, full prompts and output lengths, across repeated runs and console/cart configurations. Record ROM/source/pack hashes, flags, PI settings and clocks.
9. Task success and text-normalized latency for the deployed pack. Neither a fast kernel nor a GPU quality score establishes useful physical-console generation.

At the provisional rate, the strongest supported statement is: **13–15 MB/token plus a trained fused integer execution graph gives a credible one-second research path; the current ~48–50 MB Falcon stream does not.** The lowest-risk way to test that path is recovering F1, with a quality-first 16-layer fallback or the small-state native student if the pruning/head bottleneck fails.

## 13. Primary reading list

| Source | Contribution to this study |
|---|---|
| [Nintendo programming manual §3.3](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro03/03-03.html) | Verifies eight vector elements and 4 KiB each IMEM/DMEM. |
| [Nintendo §3.6 memory/cache](https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro03/03-06.html) | Verifies 8 KiB write-back D-cache, 16-byte lines and DMA alignment/coherency responsibilities. |
| [NEC VR4300 user's manual](https://bitsavers.trailing-edge.com/components/nec/mips/1995_NEC_VR4300_MIPS_RISC_Microprocessor_Users_Manual.pdf) | Cache organization, Count half-clock behavior and CPU arithmetic/cache semantics; searchable mirror linked above. |
| [RSP Programmer's Guide](https://bukosek.si/hardware/collection/sgi-o2/n64-rsp-programmers-guide.pdf) | Exact vector multiply/accumulator, DMA, pipeline, memory and overlay behavior for a kernel designer. |
| [Falcon Tiny pinned config](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/blob/e6389502a0b12cd8da894b395ba5bf7436873b16/config.json), [Base checkpoint](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Base) | Exact dimensions, full-precision starting assets and tokenizer/transfer contract. |
| [Falcon-H1 report](https://arxiv.org/abs/2507.22448) | Parallel attention/SSM design and training rationale; does not establish custom N64 student quality. |
| [MobileLLM](https://arxiv.org/abs/2402.14905) | Deep/narrow models, GQA and immediate sharing; motivates counting unique bytes separately from repeat computation. |
| [Mamba2/SSD](https://arxiv.org/abs/2405.21060) | State tensor structure and train/decode algorithms; highlights that GPU training efficiency is not RSP decode efficiency. |
| [Griffin](https://arxiv.org/abs/2402.19427) | Gated diagonal recurrences plus attention as a cheap-state alternative. |
| [Minimal recurrent units](https://arxiv.org/abs/2410.01201) | Simple trainable recurrences; a mechanism reference, not sufficient language-quality evidence. |
| [Gated DeltaNet](https://arxiv.org/abs/2412.06464) | Targeted memory updates and normalization; permits a concrete small-head state/traffic budget. |
| [RWKV-7](https://arxiv.org/abs/2503.14456) | Generalized delta recurrence and released training code; motivates transition-stability audits. |
| [Kimi Linear](https://arxiv.org/abs/2510.26692) | Finer-grained delta gating; interesting only after state and fixed-point mapping are quantified. |
| [Olmo Hybrid, 2026](https://arxiv.org/abs/2604.03444) | Contemporary evidence that attention/recurrent hybrids deserve quality comparisons, not only speed comparisons. |
| [Linear attention comparisons, July 2026](https://arxiv.org/abs/2607.07953) | Matched architecture/training comparisons and routing negatives; explicitly no measured inference-speed benchmark. |
| [Complex KDA, September 2026](https://arxiv.org/abs/2609.24797) | Recent expressivity/stability mechanism; signed/wider gates require new integer analysis. |
| [MobileMoE, 2026](https://arxiv.org/abs/2605.27358) | Trained shared/routed experts and staged QAT; smartphone speed and licensing do not transfer automatically. |
| [Colibrì pinned source](https://github.com/JustVugg/colibri/tree/ce370e87d7b623d7759b52ec2007d75fc5b0e87e) | Expert records, pins, caches and predictive I/O; separates exact placement from approximate router policies. |
| [Cache-Conditional Experts](https://arxiv.org/abs/2412.00099) | Cache-aware mobile routing research; switching IDs is a quality policy, especially consequential for top-one routing. |
| [MoBE, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/431d53d513461ff155d5bc8faa9a440c-Abstract-Conference.html) | Basis/factor compression across experts; motivates counting intermediates and shared-basis residency explicitly. |
| [SummerCart64 official features](https://summercart64.dev/features.html) | 64 MiB SDRAM and ~23.8 MiB/s SD/USB loading claim; does not measure sustained N64 PI decode. |
| [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285) | Native ternary training at a much larger scale; motivates executable two-bit trit layouts, not entropy-based speed claims. |
| [BitDistiller](https://arxiv.org/abs/2402.10631) | QAT plus distillation for sub-four-bit weights; adapt losses to the actual N64 integer contract. |
| [LBLLM, 2026](https://arxiv.org/abs/2604.19167) | Recent staged extreme quantization/distillation; group bitmaps and activation formats still require their own RSP cost proof. |
| [SmolLM Corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | Curated-text/instruction starting points with public dataset cards; split and license review remain required. |

An independent later architecture review should challenge the head-rank and transition-stability assumptions, recompute the latency envelopes from a physical trace, and decide whether the recovered Falcon student, immediate shared blocks, or a small Gated DeltaNet replacement is best. It should receive this report and immutable manifests, not conclusions forwarded to the current implementation agent without the user's authorization.
