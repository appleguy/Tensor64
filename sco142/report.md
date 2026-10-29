# SCO-142 — Mamba2 / hybrid-SSM student assessment

**2026-10-29 · UNCLEAN · research and arithmetic only.**

**Decision: take forward only to a bounded, hardware-first hybrid screen behind the KD pair. Park a wholesale Mamba2 replacement and any training configuration that fails the byte/precision preflight.** A small attention fraction is a credible research direction; constant-state decoding alone does not establish N64 suitability. The standard expanded Mamba2 block has substantial state and dense projections. At 256 tokens, GQA can have less cache than Mamba2.

Evidence labels: **REPORTED** means a cited external result or an explicitly supplied project fact, not a reproduction. **ANALYTIC** means a calculation conditional on stated shapes/anchors. **HYPOTHESIS** means a proposed experiment or interpretation. Execution classes: this report's numerical cost results are **ANALYTIC**; arithmetic verification is **HOST**. There are no new Tensor64 HOST inference/training, EMU, SIM or PHYS results. Published accelerator results below are external REPORTED evidence, never N64 results.

**UNCLEAN residual list:** canonical Tensor64 source, architecture JSON, reference implementation, ARM preregistration and local scan-precision study were inaccessible under this research assignment; hardware anchors came from the brief and were not independently checked; data provenance/deduplication/benchmark overlap remain unresolved; exact teacher/tokenizer/checkpoint/target-cache lineage and current MoE/Engram sizes are unavailable; quantization metadata, allocator lifetimes and kernel constants remain unmeasured. No clean-data claim. Never train on or score the lockbox role.

## 1. What is being costed

The brief supplies: stock 93.75 MHz VR4300, RSP with 4 KiB DMEM, 8 MiB RDRAM, up to 512 MB cartridge; d≈512, 16K vocabulary, five shared groups traversed twice, MoE FF, hashed Engram rows, rank-128 output, INT4/Q6, ≈90M stored parameters and 256-token context. Fully resident dense models are excluded. The analysis assumes batch-one autoregressive decode, not batched prefill.

**REPORTED lineage:** Mamba2 is SSD with a scalar transition per head, distinct from Mamba1's per-channel diagonal transition. Its GPU algorithm is not an RSP implementation. The original paper includes 125M scaling experiments at 2.5B tokens and a 350M, 7B-token hybrid ablation; five attention blocks among 48 gave perplexity 8.28 versus 8.60 for pure Mamba2 and 8.68 for Transformer++. Its reported GPU SSD speedups exploit matrix units. None answers the 100–200M-token N64 question. [Dao & Gu, arXiv:2405.21060v1, §§7,9 and Appendix D](https://arxiv.org/html/2405.21060v1).

**ANALYTIC shape contract:** let d=512, inner width I=e·d, head width P=64, H=I/P, B/C groups G=1, state dimension N∈{64,128}, convolution width k=4. Default expansion e=2 gives I=1024 and H=16. State is H×P×N = I·N scalars, not merely H×N. Sharing B/C does not remove the P factor. These shapes follow the official **v2.2.2** module's projections, decode step and cache allocation; no local Tensor64 implementation equivalence is asserted. [Official tagged Mamba2 source](https://raw.githubusercontent.com/state-spaces/mamba/v2.2.2/mamba_ssm/modules/mamba2.py).

Counted projection weights/MACs per token:

`W_linear = d(2I + 2GN + H) + Id`

`W_conv = k(I + 2GN)`

Packed weight bytes = `(W_linear + W_conv)·bits/8`. These are lower-bound payloads before scales, zeros, padding, norms, A/D/dt scalars and biases. The small tensors may need higher precision and should normally remain resident. A Q6 column means ideal six-bit packing, not a specific production format.

For recurrent state `S[h,p,n]`, decode computes `S'=a_h S + (dt_h x_hp)B_gn`, then `y_hp=Σ_n C_gn S' + D_h x_hp`. With `dt*x` factored once per channel, the core uses **3IN multiplications and about 2IN additions**, plus I multiplications for dt*x and small pointwise operations. Equivalently, per state element: two MACs plus one multiply. The table also gives a conservative multiply-as-MAC-equivalent total; it is not a count of fused hardware instructions. Exp/softplus/SiLU, normalization, requantization, unpacking and address/control work are excluded and must be timed.

## 2. Per-layer decode bytes, state and compute

All entries **ANALYTIC**. Bytes are exact payload bytes; KiB=1024 bytes. State16 means 16-bit storage, not a claim that BF16, FP16 and INT16 behave alike.

| Mamba2 configuration | Linear MACs | Conv MACs | Scan multiplies / adds | Counted total MAC-equivalent* | INT4 / Q6 / INT8 weight bytes per uncached invocation |
|---|---:|---:|---:|---:|---:|
| e=2, H=16, N=64 | 1,646,592 | 4,608 | 196,608 / 131,072 | 1,847,808 | 825,600 / 1,238,400 / 1,651,200 |
| e=2, H=16, N=128 | 1,712,128 | 5,120 | 393,216 / 262,144 | 2,110,464 | 858,624 / 1,287,936 / 1,717,248 |
| e=1, H=8, N=64 (capacity ablation) | 856,064 | 2,560 | 98,304 / 65,536 | 956,928 | 429,312 / 643,968 / 858,624 |

*Projection+conv MACs plus scan multiplication count; excludes dt*x and the listed nonlinear/overhead work. Reducing only `d_ssm` while retaining the larger `d_inner` leaves much of the projection cost intact; e=1 changes the whole block and is a quality/capacity ablation.

| Mamba2 configuration | Recurrent scalars | State8 / State16 / State32 bytes | Conv ring16 bytes | Total State16 incl. ring | Minimum fused recurrent read+write16 bytes/token |
|---|---:|---:|---:|---:|---:|
| e=2, N=64 | 65,536 | 65,536 / 131,072 / 262,144 | 9,216 | 140,288 (137 KiB) | 262,144 |
| e=2, N=128 | 131,072 | 131,072 / 262,144 / 524,288 | 10,240 | 272,384 (266 KiB) | 524,288 |
| e=1, N=64 | 32,768 | 32,768 / 65,536 / 131,072 | 5,120 | 70,656 (69 KiB) | 131,072 |

The ring uses k slots as in the reference allocation. A specialized k−1-history implementation saves one slot/channel. Ring traffic and activation/weight DMA are additional to the last column. A fused update/readout can consume the newly updated state before writing it back; separate update and readout passes need another state read. State8 still needs scales; it is not assumed acceptable.

**RSP placement:** persistent state and convolution history must live in RDRAM. Even one 16-bit head occupies P·N·2 = 8/16 KiB for N=64/128, larger than DMEM. A possible HYPOTHESIS is a tile of eight channels×64 states, or four channels×128 states: each state tile is 1 KiB; double buffers are 2 KiB, leaving space for B/C, scales and scratch within 4 KiB. This is a proposed packing, not microcode validation. Maintain partial readout sums and fuse read/update/readout/store; avoid materializing the whole outer product.

For attention, assume eight query heads of width 64. Let K be total KV width (512 MHA, 128 two-KV-head GQA, 64 MQA). Projection weights/MACs=`2d²+2dK`; QK plus AV=`2Td`=262,144 MACs at T=256. KV16=`2TK·2` bytes, read approximately once/token with a tiled implementation; write=`2K·2`. Softmax/position operations and FF are excluded.

| Attention mixer, T=256 | Projection / QK+AV / total MACs | INT4 / Q6 / INT8 weight bytes | KV16 bytes | KV8 bytes | KV16 write/token |
|---|---:|---:|---:|---:|---:|
| MHA, 8 KV heads | 1,048,576 / 262,144 / 1,310,720 | 524,288 / 786,432 / 1,048,576 | 524,288 | 262,144 | 2,048 |
| GQA, 2 KV heads | 655,360 / 262,144 / 917,504 | 327,680 / 491,520 / 655,360 | 131,072 | 65,536 | 512 |
| MQA, 1 KV head | 589,824 / 262,144 / 851,968 | 294,912 / 442,368 / 589,824 | 65,536 | 32,768 | 256 |

Attention here is a mixer only. A conventional full Transformer block adds its FF: for example a gated FF with f=1024 adds 3df=1,572,864 weights/MACs and 786,432 INT4 bytes. Mamba2 already incorporates gating/channel projections, but a Tensor64 Mamba+MoE+Engram group also pays its separate FF/lookup costs. Apply the same actual MoE/Engram ledger to both arms; do not compare a whole Mamba block with an attention-only block as if they had equal capacity.

**O(1) is conditional value at T=256:** ignoring the small convolution buffer, equal-precision recurrent and KV storage cross at `T = IN/(2K)`. For e=2, N=64 this is 64 tokens for MHA, 256 for GQA2 and 512 for MQA; double those lengths at N=128. Thus Mamba2 N=64 saves 4× recurrent storage versus MHA's KV at 256, roughly ties GQA2 before the ring, and loses to MQA. Mamba State16 read+write is twice its stored size, whereas attention principally reads KV and appends a small amount. At this short context a storage tie does not imply a bandwidth tie. An SSM also compresses context rather than preserving individually addressable K/V records. For an exactly bounded 256-token comparison, reset both models on identical windows; carrying SSM state indefinitely while evicting attention KV would change available context.

## 3. Whole-model N64 implications and overlap

**REPORTED supplied anchors:** RSP DMEM 4 KiB; RDRAM→DMEM SP DMA ≈306–376 MB/s; PI≈5.3 MB/s on one rung only; uncached CPU loads ≈10–19 MB/s; 512×512 INT4 M=1 GEMV=94,929 Count ticks at nominal 46.875 MHz; RSP INT4 tile ≈160 MMAC/s marginal at M≥4. These lack local artifact hashes in this assignment, so they calibrate scenarios rather than certify rates.

**ANALYTIC consequences:**

| Scenario | Payload/timing calculation | Implication |
|---|---|---|
| Single uncached e=2 Mamba mixer | INT4 PI time 0.156 s (N64) / 0.162 s (N128) at supplied rung | Streaming can dominate this block |
| Ten e=2 Mamba invocations | 8,256,000 / 8,586,240 weight bytes; PI alone 1.558 / 1.620 s | Fails 1 token/s in this uncached scenario before FF/head/Engram |
| Five unique Mamba groups looped twice | 4,128,000 / 4,293,120 unique INT4 bytes; 1,402,880 / 2,723,840 State16 bytes for ten logical depths | Sharing saves parameters; each logical depth still needs separate temporal state |
| Proposed four Mamba N64 + one GQA2 group, looped twice | 3,630,080 unique mixer INT4 bytes; 1,384,448 state bytes; uncached mixer PI=1.370 s/token | Needs explicit residency/cache reuse; 20% attention at this coarse depth |
| Rank-128 16K output | 512×128+128×16384=2,162,688 weights/MACs; 1,081,344 INT4 bytes | Rank reduction still leaves a substantial head |
| Hybrid mixers + head + temporal state | 6,095,872 bytes; with illustrative 1 MiB runtime reserve: 7,144,448 | Leaves 1,244,160 of 8 MiB for every omitted scale, router, buffer and Engram/cache allocation; not a fit certificate |
| Full 90M INT4 payload | 45 MB; 8.49 s if all read each token at this PI rung | Cartridge capacity is not active bandwidth |

Logical depth caches must not alias just because layer weights are shared. Reusing one temporal state across both loop traversals changes the recurrence; that needs a separate model definition. Similarly, shared attention weights do not by themselves permit sharing KV generated from different hidden streams. A warm resident mixer policy must retain the needed weights across all intervening groups and tokens. Account for cold-start loads separately; a larger expert cache may compete with mixer residency.

The deployed context policy must also be explicit. A 256-token sliding attention window and an indefinitely carried SSM state are different interfaces. Matched independent windows/reset intervals are suitable for this screen, but a product requiring the exact most recent 256 tokens may need SSM recomputation or another expiration scheme. Charge any such replay, prefill and reset work in end-to-end timing; constant-size state does not make exact sliding-window expiration free.

The GEMV anchor implies 2.025 ms and about 129.4 MMAC/s for that specific tile. Linear extrapolation would put N64 Mamba's counted 1.85M MAC-equivalents near 14.3 ms, but scan/layout/nonlinear overhead is absent from that calibration. Do not use either this extrapolation or the M≥4 160-MMAC/s result as a batch-one complete-model timing. Reading N64's State16 once by SP DMA would take ≈0.35–0.43 ms at the supplied directional rate; write-back rate and arbitration need measurement. CPU traversal of a 262,144-byte read+write workload would take roughly 13.8–26.2 ms only if writes matched the reported load-rate range—an assumption, not a measured store bandwidth.

Use `latency ≥ max(PI time, RSP time, CPU critical work, shared-memory service time)` as an optimistic lower bound. A serialized sum is a pessimistic scheduling scenario, not the same bound. Build an event schedule for expert prefetch, router dependency, mixer/state DMA, Engram row fetch and output projection; report achieved overlap and stalls. Prefetching unknown experts is speculative and consumes bandwidth; independent engines can still contend on RDRAM. Model PI sensitivity at explicitly hypothetical 3 and 8 MB/s in addition to the supplied 5.3 rung. No outcome at those hypothetical rates is evidence of measured N64 bandwidth.

For ≥1 token/s, the sustained off-cartridge stream must fit the actual bandwidth budget (5.3 MB/token is only the supplied-rung ceiling at 1 token/s). Reserve time for head, active experts, n-gram rows, scales and control. A dense SSD mixer does not make streamed FF experts or Engram tables sparse automatically. Mamba's state may help predictable memory usage, but removes neither dense projection streaming nor the Tensor64 conditional-capacity problem. MoE+SSM compatibility is a design possibility, not proof of equal quality or throughput.

## 4. Quantization and fixed-point feasibility

| Evidence | REPORTED observation | Tensor64 interpretation (HYPOTHESIS / limits) |
|---|---|---|
| [Quamba, arXiv:2410.13229](https://arxiv.org/abs/2410.13229) | Mamba1 selective-scan features and output outliers make naive quantization fragile; an SSM-specific W8A8 recipe is demonstrated | Supports an INT8 reference before INT4; not Mamba2 INT16-state proof |
| [Quamba2, arXiv:2503.22879v1, §§4–6 and Appendix E](https://arxiv.org/html/2503.22879v1) | Supports Mamba1/2 W8A8, W4A8, W4A16; groups/reorders sensitive inputs and B/C; Appendix E explicitly quantizes cached states to 8-bit using grouped calibrated scales | INT4 weights and even INT8 cached states are possible with a specific recipe. W4A8 alone is not evidence for arbitrary state arithmetic. GPU gains do not port directly to RSP |
| [Nemotron 3 Super, arXiv:2604.12374, §4.3](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) | On early checkpoints, naive FP16 cache casting increased verbosity up to 40%; per-block-scaled INT16 or FP16 with stochastic rounding recovered behavior closer to FP32. Updates use FP32; deployment selected stochastic-rounding FP16 | Stronger recent warning that storage precision and recurrent error matter separately from weight precision. INT16 cache is not an all-fixed-point N64 implementation |
| Local `experiments/mamba2_scan_precision_v1` (brief only) | Owner summary says state precision matters | No local error numbers, formats or verdict imported; reconcile its hashes and conclusions before launch |

**HYPOTHESIS RSP implementation:** INT4/Q6 packed weights → unpacked INT16 lanes; per-channel/block scaling; signed INT16 state with calibrated block scales; wide accumulations and delayed rounding for state update and C readout. The SGI manual specifies eight 16-bit vector slices with 48-bit accumulators, which can support these multiply/accumulate pieces. It does not supply hardware exp, softplus or an SSM kernel. [SGI Nintendo 64 RSP Programmer's Guide, VU/Accumulator](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf).

Compute a=exp(−exp(A_log)·softplus(dt+bias)) once/head/token via CPU or bounded lookup approximations; B/C and dt are input-dependent, so they cannot all be precomputed offline. Keep positive dt and a∈(0,1], with special handling near one. On a decay grid with 15 fractional bits and an explicit representable 1.0 endpoint, a decay within roughly half an LSB (≈1.53e−5) of one may round to one. Standard signed 16-bit Q1.15 instead cannot represent 1.0 and clips at 1−2^−15, imposing a minimum decay. Either choice can distort dynamics; repeated-state error and lost small writes can dominate. This is an ANALYTIC quantizer example, not a claim that every trained head reaches that range. Block scales, rounding and decay representation need separate design; allocating more accumulator bits does not preserve precision after the state is stored.

Start with FP32 recurrence as reference; independently vary weights (W8/W6/W4), stored state (FP32/FP16/scaled INT16/INT8), B/C/dt quantization and nonlinear approximations. Compare parallel SSD prefill to sequential decode on identical windows. Simulate the actual integer shifts, saturation, rounding, scale changes and reset semantics; include long repeated-token runs, empty/padded boundaries, copy/associative-recall probes, EOS/length behavior and cancellation-heavy states. Measure state drift, clipping counts, logits, NLL and generated lengths, not only downstream accuracy. An INT16 kernel remains **unproven** until this passes; retain wider state if it fits, or park. An all-INT8/INT4 scan is not the starting assumption.

## 5. Hybrid and distillation evidence: what transfers

Published metrics below remain within their source settings; no cross-paper leaderboard or direct N64 quality prediction is constructed. Ratios count different objects (mixers vs complete blocks vs separate FFN layers).

| Primary source / lineage | REPORTED scale, ratio or method | Relevance and limit |
|---|---|---|
| [Jamba, arXiv:2403.19887v1](https://arxiv.org/html/2403.19887v1) | Mamba1+attention+MoE; chosen attention:Mamba 1:7. Ratio ablations at 1.3B parameters/250B tokens found 1:3 and 1:7 similarly effective | Supports hybrid/MoE coexistence; not small-data Mamba2 or cartridge streaming evidence |
| [Zamba, arXiv:2405.16712v1](https://arxiv.org/html/2405.16712v1) | 7B, 1T tokens, Mamba backbone with shared attention+MLP every six Mamba blocks | Parameter sharing is relevant to looped Tensor64. Its concatenated-input architecture and cache semantics must be ported explicitly; generic weight sharing is not KV sharing |
| [Nemotron-H, arXiv:2504.03624v1](https://arxiv.org/html/2504.03624v1) | 8B and 56B designs use 4/52 and 10/118 attention layers; remaining layers split between Mamba2 and FFN. GQA, P64, expansion2, k4 | About 8% of all layers means about 14–16% of sequence mixers when FFNs are excluded. No universal “8% attention” rule |
| [LFM2, arXiv:2511.23404v1](https://arxiv.org/html/2511.23404v1) | Gated short convolutions+GQA, not a Mamba2/SSD recurrence. 350M–2.6B dense family, 10–12T-token pretraining; 350M model has six attention blocks of 16, k=3 conv | Useful low-state short-conv alternative; its 37.5% attention ratio differs from SSD hybrids. Modern CPU efficiency is not N64 calibration |
| [Systematic hybrid study, arXiv:2510.04800v1](https://arxiv.org/html/2510.04800v1) | Inter/intra-layer hybrids studied with 60B-token comparisons; 1:1 favors quality, ≈1:5 a quality/efficiency balance. “100M” configuration lists 0.10B nonembedding + 0.13B embedding parameters | Prevents treating “100M” as total size. Useful controlled design evidence, still not the requested 100–200M-token regime |
| [The Mamba in the Llama, arXiv:2408.15237v2](https://arxiv.org/html/2408.15237v2), official repo `jxiw/MambaInLlama` | Progressive transformer→Mamba/Mamba2 conversion reuses attention projections; 7B/8B teachers, ≈20B distillation tokens; variants retain different attention fractions | **MambaInLlama, Mamba-in-the-Llama and The Mamba in the Llama are the same research lineage here**, not three independent confirmations. Width/vocab-compatible conversion differs from a new 512-wide student |
| [MOHAWK / Phi-Mamba, arXiv:2408.10189v2](https://arxiv.org/html/2408.10189v2) | Matrix orientation → block hidden-state alignment → weight transfer/end-to-end KD; modified Mamba2 based on Phi-1.5. 1.3B Phi-Mamba uses 3B tokens; hybrid uses 5B and retains four of 24 attention layers | Supports structured transfer, with a large inherited teacher-compatible backbone. Does not show that 100M tokens trains a random 90M student to teacher quality |
| [LoLCATs, arXiv:2410.10254v1](https://arxiv.org/html/2410.10254v1) | Attention-output MSE then LoRA; linear+sliding-window attention. v1 reports a 40M-token conversion regime, inheriting 7B/8B pretrained weights; also scales linearization larger | A low token count exists for conversion; it is not from-scratch small-SSM evidence, and LoLCATs is not a Mamba2 model |

**Evidence gap:** this non-exhaustive primary-source review did not establish a controlled 50–150M-total-parameter Mamba2+MoE+Engram result at 100–200M training tokens and 256 context. Mamba2's 125M scaling run is closer in size but uses 2.5B tokens; the other cited systems are mostly much larger or inherit pretrained capacity. At 90M parameters, 100–200M tokens is only ≈1.1–2.2 tokens per stored parameter, and “stored” differs from “active” in MoE. These ratios flag an early screen, not a predicted quality ceiling or optimum.

**KD fit (HYPOTHESIS):** architecture-independent sequence/output supervision can transfer from a transformer or MoE teacher; internal MoE routing need not be imitated by an SSM. Matrix/hidden-state alignment requires explicit depth/width projections and aligned token positions; a wide teacher cannot simply donate its attention projections to d=512. For looped students, choose a fixed teacher-layer mapping for each logical depth and count target production/storage costs. Treat this as a later ablation, not a prerequisite for the inexpensive screen.

**Tokenizer rule:** use the same frozen 16K student tokenizer for every candidate and baseline, including normalization, special tokens and boundary/reset policy. If teacher and student share an identical token space, token-level KL is valid. If the teacher tokenizer differs, direct index-wise KL over its logits and the 16K head is invalid even when some strings overlap. Prefer the KD pair's already-aligned targets; otherwise use teacher-generated text retokenized to 16K as sequence KD, identically for all arms. Cross-tokenizer logit KD is a separate controlled treatment: [ULD, arXiv:2402.12030v3](https://arxiv.org/abs/2402.12030v3) proposes an optimal-transport loss; [ALM, arXiv:2503.20083v4](https://arxiv.org/abs/2503.20083v4) uses approximate likelihood matching. Neither proves the local alignment is correct. Record byte spans and compare bits/byte across tokenizer families; ordinary token perplexities are not comparable across them.

## 6. Small-scale training recipe and fair comparison

**REPORTED stability guidance:** the official Mamba maintainers recommend FP32 master parameters with mixed-precision computation because recurrent dynamics can be sensitive; initialization hooks must preserve the targeted dt bias. [Official precision/initialization guidance](https://github.com/state-spaces/mamba#precision).

**HYPOTHESIS recipe:** preserve negative A and positive softplus-dt initialization from the pinned reference, dt∈[0.001,0.1] initially, P64/G1/k4, pre-norm residuals and gated RMS normalization. FP32 optimizer/master parameters and FP32 recurrent reference; BF16 matmuls where the admitted device supports them. No weight decay on A_log/dt_bias/D or norms; AdamW β=(0.9,0.95), ε=1e−8, other-weight decay 0.1; peak LR 3e−4, 2M-token warmup then cosine to 3e−5; gradient clipping 1.0; global batch 32,768 nonpadding tokens at length 256 via accumulation. These are conservative starting choices, not a verified Tensor64 recipe. Apply the KD pair's established matched recipe instead where available, and freeze it before observing validation outcomes. Do not tune only the SSM arm.

Log gradient norm, loss/overflow, A/dt ranges, decay mass near one, state norms, residual norms, expert routing/load balance, and Engram collisions. Reset recurrent state at exact document/window boundaries; no backprop carry across unrelated records. Explicitly mask padding. Keep MoE auxiliary losses and Engram QAT schedule identical across arms. Add state/weight QAT only after a stable floating reference; do not confound a new mixer, new teacher objective and aggressive precision in the first comparison.

| Match before comparing | Required record/control |
|---|---|
| Data and role isolation | Same UNCLEAN training manifest/hash, order, packing, document resets, 100M/200M counted nonpadding tokens; exclude lockbox from training AND scoring; freeze a separate allowed development evaluation set |
| Tokenizer/context | Same 16K tokenizer bytes/hash, 256-token windows, masks and BOS/EOS handling; no extra SSM history |
| Capacity/work | Stored/trainable/active params separately, unique vs loop-used parameters, 5×2 logical depths, same rank128 head; total size within ±5% if possible; report any mismatch rather than padding a claim |
| Conditional capacity | Same MoE experts/top-k/router/FF width, Engram rows/hash seeds/QAT and streamed bytes. Mixer-only substitution is primary; altered expert count or e=1 gets a new config/label |
| Teacher and KD | Same exact teacher checkpoint + quantization + tokenizer hashes, target generation seed/temperature/prompts, target cache hashes, KL/CE weighting and KL support/tail treatment; compare CE baselines and KD arms separately |
| Budget and optimization | Same initial seed and batch/token schedule; report wall time, GPU model, FLOPs estimate and all teacher-scoring cost; token-matched primary and compute-matched secondary, never silently exchange the two |
| Assessment | NLL/perplexity at identical tokenizer, per-domain bits/byte, copy/associative recall at fixed spans, permitted short task tests, fixed decoding and EOS/length; latency includes PI/state/head/expert/Engram work |

For a newly needed same-tokenizer loss, a preregistered starting point is `0.5 CE + 0.5 τ² KL(teacher || student)` with τ=2; reuse the KD pair objective if already set. A top-k cache needs omitted probability mass and a defined tail approximation; do not normalize an arbitrary truncated support and call it full KL. For cross-tokenizer sequence KD, use CE on the same generated texts and a fixed raw/generated mixing ratio in every arm. Missing compatible targets are a preparation task, not a reason to compare different supervision.

## 7. Bounded screen for the Lead

**HYPOTHESIS preregistration; no job launched or scheduled by this report.** Queue behind the KD pair. This is an architecture screen, not authorization to download weights, use paid services or change hosts. The training scope is owner-authorized, but **each GPU job still requires fresh resource admission**: read-only WRX snapshot with UTC timestamp and hash from CEO on SCO-136/SCO-124. Do not initiate any action at/after **2026-10-29 18:00Z**; an unstarted screen needs a later assignment/window. No console, firmware, voltage, power-cycle or spend.

| Phase | Concrete specification | Bound / stopping decision |
|---|---|---|
| 0: source/byte/precision preflight | Lead reconciles this report with existing Mamba2 reference, scan study and ARM preregistration; pins their commits/hashes. Freeze B=current looped-MoE-Engram baseline; H=replace four of five shared mixers with Mamba2 e2,N64,P64,G1,k4 and retain one GQA2 mixer at shared position3 (20% attention over ten traversals); P=all five mixers Mamba2 N64. Keep actual FF/Engram/head unchanged, ≈90M total target, acceptable 50–150M and record precise counts | No full training until exact allocator ledger fits 8 MiB with **≥1 MiB declared runtime reserve**, all metadata included, packed cartridge image ≤512 MB, state/cache lifetimes correct, and a calibrated complete-token estimate ≤0.8 s at the measured admitted bandwidth scenario. The 0.8 s threshold is a proposed 20% timing margin. If unsupported, label estimate unknown, not pass |
| Precision preflight detail | Reuse permitted non-lockbox calibration text. HOST/SIM integer-state versus FP32 sequential reference at 256 tokens plus reset/long-run stress; W8 baseline then intended W4/Q6 with INT16 state, exact round/saturation. N128 is a state-size ablation only if N64 recall fails and the ledger still fits | Proposed thresholds: no saturation on the declared stress set; quantized heldout NLL delta ≤0.03 nat/token and permitted copy/recall accuracy loss ≤2 percentage points. FP32-state option must also fit. Failure parks that representation before GPU training |
| 1: 100M-token elimination | B/H/P, common seed, same 100M tokens and KD targets; reuse B from KD pair only if all controls match. Evaluate at 25/50/100M; no hyperparameter search | **≤4 admitted GPU-hours/arm, ≤12 total** including B if rerun. Checkpoint and mark incomplete if a cap is hit before 100M; never rank against a completed arm as if token-matched |
| 2: 200M-token confirmation | Continue the better H/P arm and matched B for another 100M each; unchanged loss and schedule preregistered for total 200M | **≤3 GPU-hours/arm, ≤6 total**. No new seed claim; seed replication is a later assignment |
| Calibration/export/evaluation allowance | Short admitted GPU calibration if needed, limited final QAT using tokens within the common budget, integer replay, export/ledger refresh and allowed evaluations; cached teacher targets reused | **≤6 GPU-hours**, aggregate screen ceiling **24 GPU-hours**, no spend. If new teacher scoring is necessary it must fit the same cap or the screen pauses for rescoping; it is never free/omitted compute |

If H or P cannot meet phase 0 with e=2, the Lead may preregister an **e=1 mixer substitution before training**, redoing capacity and byte matching; do not change expansion after viewing screen quality. If all fit options fail, park Mamba2 and retain the current KD pair. LFM2-like short-conv+GQA is a separately named next research candidate, not a successful Mamba2 fallback result.

**GPU-hours are hard experimental caps, not measured runtime predictions.** A dense-equivalent `6·90M·100M≈5.4e16 FLOPs` per 100M-token arm gives ≈1.5–3 GPU-hours at hypothetical sustained 10–5 TFLOP/s, before model-specific overhead; loop reuse, sparse experts, SSD and teacher production change this estimate. Four hours requires ≳3.75 TFLOP/s on that proxy. The initial admitted pilot must measure real tokens/s and memory without assuming a GPU type or availability. Do not purchase capacity to meet a cap.

**Metrics and fixed decision rule (HYPOTHESIS):** primary is paired non-lockbox development NLL/token at the identical 16K tokenizer and 256 context, on ≥1M permitted tokens with document bootstrap intervals; report domain NLL/bits-per-byte separately. Secondary: fixed 256-context copy/associative recall at spans 32/128/256, allowed short task accuracy, EOS rate/generated length, INT precision degradation, peak bytes, active streamed bytes and calibrated end-to-end tokens/s. No lockbox benchmark, including teacher scoring. Use identical decoding/seeds. One seed plus a bootstrap does not measure training-seed variance.

At 100M, retain a candidate only if its NLL is within **0.05 nat/token** of B (≈5.1% perplexity ratio) and no required short task/recall metric loses >2 percentage points, while phase 0 still passes. At 200M, take forward to implementation validation only if all limits still pass and either (a) quality is within 0.03 nat/token and calibrated end-to-end latency improves ≥15%, or (b) NLL improves ≥0.03 nat/token with paired interval excluding zero and latency remains ≤0.8 s/token. Report actual confidence intervals and distinguish the analytic estimator's uncertainty from sampling uncertainty. Borderline/underpowered/incomplete or hardware-uncalibrated outcomes **park pending a separately scoped confirmation**, not “go.” A take-forward decision here means an instrumented implementation/seed-confirmation task; it is not proof of ≥1 token/s on hardware.

## 8. Reproducibility, verification and exact handoff

Local deliverables: `sco142/report.md`, `sco142/cost_model.py`, `sco142/cost_ledger.json`. The calculator uses only standard-library arithmetic and the declared shapes; it does not access a model, data corpus, GPU or canonical repository. The issue document adds the observed commit ID, file hashes and command receipts after these files are saved.

Commands: `/opt/homebrew/bin/python3 sco142/cost_model.py > sco142/cost_ledger.json`; independent arithmetic assertions check state shape/doubling, attention KV ratio, MHA projection count and the hybrid temporal-state total. Validation checks the generated JSON and table numbers; it does **not** test an inference kernel, quantizer or trained model. Primary web research was fetched via `web.run` on 2026-10-29; citations pin paper versions where used and official Mamba code tag v2.2.2. No checkpoint/artifact download or inference was performed. No canonical Tensor64 tree changes.

**What this does NOT show:** no measured Tensor64 quality, clean-data status, precision acceptance, actual RDRAM fit, sustained PI rate, GPU training time, ≥1 token/s N64 throughput, successful distillation, ARM result or physical-console result. Existing local studies are acknowledged only through the supplied summaries, without fabricated conclusions or hashes.

**Exact next step:** Lead reads the saved issue `report`, reconciles phase 0 with the three named existing Mamba2 artifacts and current KD-pair manifests, then records the frozen H/P/B configs and complete bytes/schedule ledger. If that passes, queue the 100M-token screen behind the KD pair, acquiring a fresh timestamped+hashed WRX admission for every GPU job and respecting 18:00Z. If phase 0 fails, record the offending bytes/precision/timing constraint and park without training. No duplicate owner training/privacy approval is requested.
