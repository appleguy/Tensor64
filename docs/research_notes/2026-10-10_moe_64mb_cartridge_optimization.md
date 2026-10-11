# Sparse Mixture-of-Experts for a 64 MB Tensor64 cartridge: granularity, routing, quantization, and physical co-design

**Date:** 2026-10-10

**Scope:** Decoder-only micro-SLMs pre-trained from scratch, with sparse FFNs on Nintendo 64 + Expansion Pak + SummerCart64, within a flat cartridge ROM image.

**Evidence status:** Literature-supported architectural analysis plus exactly reproducible analytic byte ledgers. **No MoE training result or MoE end-to-end physical console timing is claimed.**

**Primary project references:** [Owner requirements](../USER_REQUIREMENTS.md), [Q1 quality baseline](../T64_Q1_QUALITY_VARIANT_SPEC_2026-10-10.md), [N64 physical architecture](../N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md), [ternary/RSP research](2026-10-10_bitnet_ternary_simd.md), [native ternary probe](2026-10-10_ternary_rsp_decode_probe.md), [SC64 capacity audit](2026-10-10_sc64_512mb_hardware_banking.md), and [RDRAM/PI research](../PI_RESEARCH_PHYSICAL_SYNTHESIS_2026-10-05.md).

> **Bottom line.** Start with a **384-width, eight-layer, 16- or 20-routed-expert Top-2 INT4 MoE**. Expert intermediate width 224 gives approximately 128 KiB per expert and **2.093 MB of routed-expert PI traffic per token**, irrespective of whether 16 or 20 experts exist per layer. These models have **37.8M or 46.1M total parameters**, respectively. Compare a **32-expert, width-144, 47.3M** fine-granularity variant at the same approximate total parameter scale: it uses **1.348 MB/token** but activates fewer expert MACs. A 32-expert width-224 model is a valuable **70.9M-parameter capacity stretch**, *not* a sub-50M micro-SLM. Do not choose 64 experts solely by analogy with DeepSeek-V3. Do not assume INT2 or ternary experts are less precision-sensitive than dense FFNs.

## 1. Definitions, constrained resources, and evidence hierarchy

### 1.1 Separate three different budgets

1. **Flat cartridge ROM:** SummerCart64 exposes `0x10000000–0x13FFFFFF`, a **64 MiB = 67,108,864 B** directly mapped SDRAM window. In this report every image also fits a **conservative decimal 64,000,000-byte** envelope. No hidden 512 MB SDRAM, no bank-switching, no SD paging, and no reflashing during generation are assumed. The separate >64 MiB SD-backed architecture is *out of scope* [P1].
2. **N64 RDRAM:** Expansion Pak system has **8 MiB physical RDRAM**. Reserve **at most 4,000,000 decimal bytes** for the model-resident working set (shared weights, router weights, tied embedding/head, KV, staging and activation scratch), not 4 MiB just for model weights. The remainder accommodates executable, runtime, video, stack, and diagnostics. The reserve is a *design contract*, not a measurement of every libdragon build.
3. **Physical PI transfers:** accepted Tensor64 calibration reports **11.982 decimal MB/s** for favorable sustained physical PI DMA, under the canonical PI timing profile; CP0 Count calibration is approximately 46.875 MHz. This is a bandwidth ceiling used to calculate a **transfer-only lower bound**, not guaranteed average throughput for short, separated expert reads [P2, P3].

The ROM stores expert tensors **and** a loadable copy of all resident weights, tokenizer, metadata, executable, and packing metadata. Loading resident weights at initialization does not create per-token PI traffic, but does occupy ROM. ROM capacity, runtime RDRAM, and bytes moved per token must each be reported separately.

**Labels:** **[L]** peer-reviewed or preprint literature; **[P]** existing Tensor64 physical measurement or directly sourced hardware implementation; **[A]** exact analytic ledger under stated packing conventions; **[H]** proposed implementation or training hypothesis, awaiting testing. Paper-reported large-model quality is not evidence for micro-SLM quality or console speed.

### 1.2 Core modeling assumptions

- Decoder-only, eight physical layers unless marked otherwise; hidden width `d=384`; six query heads (64-dimensional) and two KV heads (64-dimensional), so `d_KV=128`.
- `V=4096` BPE vocabulary, **tied input embedding and output projection**; full vocabulary scoring reads resident weights, not ROM. Alternative 8192-vocabulary architecture must rebudget both ROM and RAM.
- SwiGLU routed experts, **three matrices per expert**, no bias: `W_up,W_gate \in R^{f\times d}` and `W_down \in R^{d\times f}`. A single expert contains `P_e=3df` parameters. Attention per layer has `P_a=2d^2+2dd_KV=393,216` weights. The attention projections and routers reside in RDRAM, with expert bodies in cartridge SDRAM.
- Representative resident context window is **384 tokens**, INT8 KV pairs; a 512-token extension is explicitly recalculated in Section 6.
- INT4 matrices are nibble-packed, INT2 matrices four weights per byte, ternary matrices five trits per byte. Every matrix has one **16-bit scale per 8-output by 64-input tile**, matrix allocation rounded up to 256-byte boundaries, and each expert a 64-byte header plus 256-byte-aligned allocation. These scales/alignments are **Tensor64 accounting conventions**, not asserted to be a standard native BitNet layout.
- Each layer has its *own* expert bank and router, with no implicit expert tying across layers. No shared FFN is charged unless separately specified. Router weights are INT8 in RDRAM with per-row scales and 16-bit logits/bias state.

### 1.3 What the literature actually transfers

| Evidence | Established result | What does *not* follow at 10M–50M |
| --- | --- | --- |
| Switch Transformer [L1] | Top-1 selection can train effectively; load-balancing loss is useful. | A top-1 router with very small experts necessarily preserves syntax quality. |
| ST-MoE [L2] | Router logit z-loss improves training stability; top-k choice and normalization matter. | Its coefficients are optimal without a micro-scale sweep. |
| DeepSeekMoE [L3] | Fine expert segmentation **with corresponding change to active count**, plus shared experts, improves specialization at billion-parameter scale. | A 64×128 KiB Top-2 variant is better than 16×128 KiB on a 384-wide micro-SLM. |
| DeepSeek-V3 [L4] | Dynamic load-control bias permits nearly auxiliary-free *global* balancing at 671B total parameters; V3 still adds a small sequence-wise balance term. | Bias-only control automatically prevents dead experts with tiny pretraining batches. |
| OLMoE [L5] | From-scratch sparse training and 64-expert routing are practical at ~7B total / ~1B active, with eight activated experts. | Eight-on-64 is equivalent to two-on-64 or representative of micro-scale token exposure. |
| MoEQuant [L6] | MoE PTQ is often **harder** because calibration samples are sparse/imbalanced per expert. | Expert sparsity makes INT2/ternary **intrinsically** more robust than dense backbones. |
| BitNet b1.58 [L7], ParetoQ [L8], precision laws [L9] | Low-bit-aware training can beat naive low-bit PTQ; 2-bit/ternary can be competitive under controlled methods. | These findings validate ternary **micro-MoE** training, exact fixed-point RSP decoding, or an INT2 quality advantage. |

The most important extrapolation gap is **two to four orders of magnitude in parameter count**. This is a hardware-aware *candidate ranking*, not a published optimum for micro-MoEs.

## 2. Expert granularity: bytes, active width, and trainable capacity

For routed expert count `N`, selected experts `k`, physical layers `L`, intermediate width `f`, and deployed bits/weight `b`:

\[
P_{\mathrm{routed}}=L N(3df),\quad
P_{\mathrm{active,FFN}}=L k(3df),\quad
B_{\mathrm{stream}}\simeq LkS_e,
\]
\[
S_e = \operatorname{align}_{256}\left(
64+\sum_{W\in\{W_{\rm gate},W_{\rm up},W_{\rm down}\}}
\operatorname{align}_{256}\left(B_{\rm packed}(W)+2\left\lceil M_W/8\right\rceil\left\lceil K_W/64\right\rceil\right)\right).
\]

For INT4 and INT2, `B_packed(M,K)=ceil(MK/2)` or `ceil(MK/4)`. For five-trit coding it is **row-major** `M ceil(K/5)`, not the unconstrained information-entropy floor of log2(3) bits per weight. Scale metadata, rounding and a header make actual storage slightly larger than nominal weight bits.

**Matched-bank illustration at `d=384, L=8`:**

| Comparison | Experts/layer | Intermediate `f` per expert | Approx. expert allocation | Routed parameter count | Active `f`/layer | PI expert payload/token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Few broad specialists, Top-1 | 8 | 896 | **508.75 KiB** | 66.06M | 896 | **4.168 MB** |
| Few broad specialists, Top-2 | 8 | 896 | 508.75 KiB | 66.06M | 1792 | **8.335 MB** |
| Fine specialists, Top-2 | 32 | 224 | **127.75 KiB** | 66.06M | 448 | **2.093 MB** |
| Fine specialists, Top-4 | 32 | 224 | 127.75 KiB | 66.06M | 896 | **4.186 MB** |

The coarse Top-1 and fine Top-4 variants have almost the same **routed total parameters, active FFN width, and streamed payload**. Changing coarse Top-1 to fine Top-2 halves the *active* FFN as well as PI bytes. Hence a quality difference cannot be assigned only to finer routing. For fair experiments compare **(a)** fixed total ROM bytes, **(b)** fixed activated FFN MACs/bytes, and **(c)** fixed end-to-end latency as distinct Pareto slices.

The 8×512 KiB versus 32×128 KiB example represents ~4 MiB total expert weights **per layer** in either case; **64×128 KiB doubles** the per-layer pool to ~8 MiB. Exact candidate allocation matters because repeated across eight layers, 64×127.75 KiB requires **63.875 MiB for routed experts alone**, and **66.828 MiB** after shared tensors and a small image reserve. It **does not fit** a 64 MiB flat cartridge. Six such layers, or smaller experts, do fit.

### 2.1 Why granularity cannot grow without limit

- **Representational floor:** a width-128 or width-144 SwiGLU expert receives a 384-dimensional input but has a narrow intermediate bottleneck. Top-2 sums two nonlinear subspaces; it does not reconstruct an equivalent width-288 monolithic nonlinear FFN in general. Narrow specialists can underfit ubiquitous morphology, grammar and punctuation.
- **Token exposure:** with `T` training tokens, expected uniform assignments per expert per layer are `Tk/N`, not `T`. At two billion tokens and Top-2, **20** experts receive ~200M assignments each; **64** receive ~62.5M. Routing imbalance can make tail experts dramatically poorer. Both numbers are assignment expectations, not independent corpus coverage.
- **Training update noise:** for a batch of `B` tokens, expected per-expert count is `Bk/N`, with a rough binomial standard deviation `sqrt(B(k/N)(1-k/N))` under iid uniform routing. Context/sequence correlations worsen the effective sample size.
- **Specialization ceiling:** DeepSeek's scaling result supports splitting experts *and raising selected-k in proportion* when preserving active capacity. Under a hard PI cap, raising k cancels much of the traffic saving.
- **Engineering overhead:** more experts enlarge router (`LNd`), calibration/state, ROM directory, independent expert read commands and boot validations. It is not important to multi-GPU all-to-all on the N64, but matters when each routing decision initiates a cartridge fetch.

**Working hypothesis:** 16–32 experts/layer and Top-2 is the most defensible *first micro-scale frontier*. Test 8, 16, 20, 32 and 64 rather than promoting this to fact. Favor an always-on small shared FFN or selected dense FFN layers if syntax/grammar degrades under hard routing; the always-on path must be charged in both active MACs and resident/streamed bytes.

## 3. Concrete candidates: actual ROM, active traffic, and parameter ledger

The following are **analytic proposals**, not trained checkpoints. All use `V=4096, d=384, GQA 6Q/2KV×64`; shared attention weights are INT4; embedding/head INT4; routers INT8. Expert allocations include headers, tile scales and 256-byte matrix alignment. **ROM totals include 512 KiB allowance** for image header, code, tokenizer, tables and other as-yet-unassigned data. Values shown as MB are **decimal**; KiB/MiB are binary. Parameter count includes routed experts, attention, embedding and router, but not scalar norm metadata. PI payloads here count *routed expert bodies only*, assuming the resident nonexpert path needs no per-token PI DMA.

| Candidate | Layers | Expert count × FFN intermediate | Top-k | Expert format | Total params | Image MiB incl. 512 KiB reserve | Expert PI MB/token | PI-only floor, ms |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| **M16-Q4** (small stable control) | 8 | 16 × 224 | 2 | INT4 | **37.80M** | **18.78** | **2.093** | **174.7** |
| **M20-Q4** (recommended <50M) | 8 | 20 × 224 | 2 | INT4 | **46.07M** | **22.79** | **2.093** | **174.7** |
| **M32-narrow-Q4** (matched <50M) | 8 | 32 × 144 | 2 | INT4 | **47.28M** | **23.42** | **1.348** | **112.5** |
| M32-Q4 (capacity stretch) | 8 | 32 × 224 | 2 | INT4 | 70.88M | 34.80 | 2.093 | 174.7 |
| M48-Q4 (ROM-capacity stretch) | 8 | 48 × 224 | 2 | INT4 | 103.96M | 50.81 | 2.093 | 174.7 |
| M64-6L-Q4 (shallower, very fine) | 6 | 64 × 224 | 2 | INT4 | 103.17M | 50.43 | 1.570 | 131.0 |
| C8-wide-Q4 (few large, Top-1) | 8 | 8 × 896 | 1 | INT4 | 70.80M | 34.59 | 4.168 | 347.9 |
| C8-wide-Q4 (Top-2 control) | 8 | 8 × 896 | 2 | INT4 | 70.80M | 34.59 | 8.335 | 695.6 |
| M32-Q2 (lower-bit *separate* experiment) | 8 | 32 × 288 | 2 | INT2 | 89.75M | 23.55 | 1.356 | 113.2 |
| M32-Tern (lower-bit *separate* experiment) | 8 | 32 × 352 | 2 | 5 trits/byte | 108.63M | 23.23 | 1.335 | 111.4 |

**Do not confuse** 23 MiB occupied with 64 MiB available: the unused ROM is *optional knowledge-table or deeper-layer capacity*, not evidence that a 46M model has somehow used 64 MiB of learned experts. If seeking better quality from that headroom, systematically increase depth, active expert width, vocabulary/embedding fidelity, or add an engram store; compare against that extra I/O or resident RAM in each case. Extra dormant experts do not help merely because they fit.

### 3.1 Worked ledger: M20-Q4

- Expert parameter count: `3×384×224 = 258,048` weights per expert. Routed experts: `8×20×258,048 = 41,287,680` parameters.
- Each expert's three packed matrices plus tiled scales, 256-byte alignment and 64-byte header occupy **130,816 B = 127.75 KiB**. Expert bank: `8×20×130,816 = 20,930,560 B`.
- Attention: `8×393,216 = 3,145,728` parameters, stored as **8 × 198,656 B = 1,589,248 B** with quantized scales and alignment.
- Tied embedding/head: `4,096×384 = 1,572,864` parameters; deployed allocation **786,432 B** (additional embedding quantization metadata must fit reserve, or be added explicitly).
- INT8 router matrices: `8×384×20 = 61,440` parameters and approximately 61,440 B plus scales/bias bookkeeping.
- Total counted parameters: `41,287,680 + 3,145,728 + 1,572,864 + 61,440 = 46,067,712`.
- Per decoded token: `8 layers × 2 routed experts × 130,816 B = 2,093,056 B`, or **2.093056 decimal MB**. PI-only time `2,093,056 / 11,982,000 = 0.1747 s`. Top-1 reduces transfer to **1,046,528 B**, but also halves active FFN compute.
- A flat ROM image also needs explicit offsets for every `(layer, expert)`, a validated format/version manifest, CRC/hash manifest as appropriate, nonexpert boot-copy tensors, tokenizer and execution code. The 512 KiB allowance is an **accounting reserve**, not a proven final linker size.

### 3.2 The apparent free lunch in INT2 and ternary is not real

M32-narrow-Q4, M32-Q2, and M32-Tern have similar **ROM and streaming bytes** but 47.3M, 89.8M, and 108.6M parameters, respectively. At the same number of selected experts, Q2 and ternary perform **roughly 2× or 2.4× as many weight operations** and have different quantization error and unpack cost. Capacity growth under fixed bytes is an attractive **research hypothesis** from precision-aware scaling laws [L8, L9], not a validated equal-quality or equal-runtime trade. An expert bank with many more parameters can be compute-limited even though its PI bytes are small.

### 3.3 Baselines and controls that prevent attribution mistakes

Include (1) Q1's existing dense 10-layer, width-512, 8192-vocabulary baseline (32.37M parameters, different task/memory profile); (2) a matched **8-layer, width-384 dense SwiGLU** baseline at several intermediate widths; (3) M16, M20 and M32-narrow; (4) M32 with INT4/INT2/ternary on **exact same topology** to isolate bit depth; and (5) matched-ROM variable-width low-bit alternatives to isolate capacity scaling. Mixing the quantizer, router, number of experts, active width and training tokens in one comparison makes it uninterpretable.

## 4. Streaming top-k experts on PI: correct dependency graph and latency floor

### 4.1 Transfer roofline

At the Tensor64 physical sustained-bandwidth upper bound `R_PI = 11.982×10^6 B/s`:

| Routed expert payload/token | Unavoidable ideal transfer time | PI-only upper rate (not achieved tok/s) |
| ---: | ---: | ---: |
| 1.348 MB (M32-narrow Top-2) | 112.5 ms | 8.89 tokens/s |
| 1.500 MB | 125.2 ms | 7.99 tokens/s |
| **2.093 MB** (M16/M20/M32-Q4 Top-2) | **174.7 ms** | **5.72 tokens/s** |
| 2.500 MB | 208.6 ms | 4.79 tokens/s |
| 4.168 MB (coarse Top-1) | 347.9 ms | 2.88 tokens/s |
| 8.335 MB (coarse Top-2) | 695.6 ms | 1.44 tokens/s |

These are **necessary bounds only**. Actual tokens/s additionally include shared attention, softmax/KV handling, activation normalization, SwiGLU, RSP unpack/GEMV, head projection, CPU work, scheduling overhead, RDRAM interference, and PI burst inefficiencies. The physical 11.982 MB/s was measured on favorable primitives; issuing many short, noncontiguous expert requests may reach a lower effective rate.

The owner's 1–2 tok/s target is a **quality-first operating target**, not an instruction to throttle a faster design. A projected 5.72 tok/s PI-only roofline does *not* predict 5.72 tok/s on actual hardware.

### 4.2 What can be issued before routing?

Ordinary pre-norm decoder order in layer `l` is:

\[
u_l=x_l+\operatorname{Attention}(\operatorname{Norm}(x_l)),\qquad
e_l=\operatorname{TopK}(\operatorname{Router}(\operatorname{Norm}(u_l))),
\]
\[
x_{l+1}=u_l+\sum_{i\in e_l} g_{l,i}\operatorname{FFN}_{l,i}(\operatorname{Norm}(u_l)).
\]

**Exact** routing for layer `l+1` cannot happen until its input `x_{l+1}` is available; this depends on finishing the current expert FFN. Moreover within layer `l`, exact FFN routing depends on *completed* attention, so one cannot simply DMA the selected FFN during that same attention without predicting the eventual router input. Forecast-routing during `l` is allowed but is **speculative**: a miss mandates a correctness-preserving demand fetch. Never secretly substitute a cached expert just to improve hits; that changes the model.

For successful speculative prefetching, record `p_hit`, wasted-byte traffic `B_waste` and actual useful bytes. With sequential PI bus demand, the lower-bound transfer becomes

\[
t_{\rm PI}\ge (B_{\rm required}+B_{\rm speculative\,waste}+B_{\rm retries})/R_{\rm achieved},
\]
and a useful schedule satisfies a dependency-aware critical-path bound rather than `max(t_PI,t_RSP)` by fiat. Being able to saturate PI while RSP computes unrelated work is **not** equivalent to being able to hide all routing stalls.

### 4.3 Proposed no-math-change executor

```text
for each generated token:
  for each physical layer l:
    x_att = attention_with_resident_weights(x, KV[l])
    logits = resident_router_int8_dot_int32_accum_then_scale(norm(x_att))
    ids, gates = stable_topk(logits, k=2)  # deterministic tie rule
    for expert_id in ids:
      offset, length = ROM_DIRECTORY[l, expert_id]
      # EXACT IDs win; predicted experts were advisory only
      schedule_contiguous_PI_DMA_in_64_or_128KiB_subchunks(offset, length)
      for each RDRAM-filled tile:
        SP_DMA_to_DMEM(tile)
        RSP_exact_quantized_gemv_and_scale(tile)
      sum_expert_output_using_FROZEN_gate(gates[expert_id])
    x = x_att + summed_expert_output
  score_resident_tied_LM_head(x)
```

This is **dependency pseudocode**, not ready-to-run N64 source. Implementations must overlap PI **n+1** with SP/RSP **n** while conserving lease ownership. One 127.75-KiB expert can be transferred through a 128-KiB staging slab without requiring its entire bank in RDRAM. Recommended first staging: **two 128-KiB PI buffers** plus 64 KiB of activation/output scratch. SP DMEM (4 KiB) needs its own sub-tiles; RSP IMEM is a separate 4-KiB program budget. CPU must use cache-coherent uncached aliases or explicit writeback/invalidate protocol around DMA; no CPU or RSP reader may touch an uncompleted PI buffer [P2, P4].

**Implementation constraints:** contiguous matrix slabs in ROM; 64/256-byte alignment; deterministic matrix scale layout; PI transfers split as required by DMA-addressing and staging contracts; no extra SDIO tier; no assumption that >64-KiB boundary crossing is free without measuring. Respect accepted PI timing register tuple and physically tested 2-KiB/64-KiB address edge behavior. Source-level SC64 row extent (2,048 B) is **not** automatically an observed penalty for full expert transfers.

### 4.4 Quantitative overlap sanity check

A width-224 expert at `d=384` entails 258,048 logical weighted operations. Even at the *optimistic* measured resident 16-bit vector GEMV ceiling of roughly 151 million MAC/s, arithmetic-only cost is **~1.7 ms per expert**. Its **130,816-byte PI read costs ~10.9 ms** in the ideal sustained regime. Thus there is not enough **same-expert arithmetic** to hide reading the next entire expert. INT4 unpacking, tensor nonlinearities and bus contention can alter this balance, and smaller bursts can lower effective PI rate. The correct expectation is **PI sensitivity with possible independent compute overlap**, not perfect hiding of 10–11 ms reads. Ternary RSP decode is not physically benchmarked end-to-end yet [P4].

The physical probe to resolve it must separately record:
- 1, 2, 4, 8 and 16 routed allocations/tok with exact ROM offsets, lengths and hashes;
- PI idle gaps, bytes/time, burst size, 2-KiB and 64-KiB crossings, DMA completions;
- RSP busy, SP DMA, DMEM tile size, end-to-end CP0 Count, simultaneous engine overlap;
- separate exact, predicted-hit, predicted-miss, and cache-preferred-*math-changing* modes;
- model quality and fixed-point output against a host oracle;
- CPU cache operations and DMA ownership transitions.

**Prediction to test:** on real N64, for small-Q4 FFNs, PI traffic likely dominates isolated expert GEMVs; router computation itself is cheap, but its **serial dependency between layers** prevents the idealized always-busy pipeline absent effective lookahead.

## 5. Preventing early-pretraining router collapse

### 5.1 Hard selection, soft learning

Let `h_t\in R^d` be the normalized FFN input, `W_r\in R^{N\times d}` resident routing weights, and `z_{t,i} = (W_rh_t)_i`. Define `p_{t,i}=\operatorname{softmax}(z_t)_i` and `S_t=\operatorname{TopK}(z_t,k)`. A common dispatched FFN is

\[
y_t=\sum_{i\in S_t} g_{t,i} E_i(h_t),\qquad
g_{t,i}=\frac{p_{t,i}}{\sum_{j\in S_t}p_{t,j}}\quad (k\ge2).
\]

The hard **selection decision** has no ordinary derivative. Gradients propagate through the **gate values on selected experts** and through the chosen expert outputs, not through the selection indicator itself. This produces a positive-feedback problem: poorly selected experts get too few updates, their outputs remain worse, and selection becomes more concentrated.

**Top-1 caveat:** if gate weights are *renormalized only over the selected set*, then `g=1` identically. The language-model loss supplies no direct derivative to the router gate through `g`. For Top-1, use the **full-softmax selected probability** `g=p_{t,i^*}` (as in Switch-style designs), another defined differentiable router surrogate, or explicit router objectives. Never silently copy the Top-2 renormalization rule to Top-1.

### 5.2 Conventional balancing and logit control

For `T` tokens, let `c_i=\sum_t \mathbf{1}[i\in S_t]`, normalized dispatch fraction `f_i=c_i/(Tk)` (sums to one), and mean preselection probability `P_i=(1/T)\sum_t p_{t,i}`. The Switch-style loss (generalized to Top-k) is

\[
L_{\mathrm{bal}}=N\sum_{i=1}^{N} f_iP_i,\qquad L_{\mathrm{bal,uniform}}=1,
\]

where `f_i` is stop-gradient, while `P_i` is differentiable. Minimized alone, it can produce artificially diffuse routing that harms task specialization. The actual data distribution is not necessarily uniform over syntactic/semantic features.

ST-MoE proposes logit z-loss:

\[
L_z=\frac1T\sum_t\big[\log\sum_i \exp(z_{t,i})\big]^2,\qquad
L_{\rm train}=L_{\rm LM}+\lambda_{\rm bal} L_{\rm bal}+\lambda_z L_z.
\]

The original ST-MoE paper reports a useful `lambda_z=0.001` and commonly uses balancing coefficient on the order of `10^{-2}`; treat both as **initial sweep points**, not micro-SLM facts [L2]. Compute router logits, logsumexp and balance statistics in FP32 during host-side training even if deployed router weights are INT8. Monitor clipping/overflow in the console integer router separately.

**Micro-scale recommended first recipe [H]:**
1. Initialize all expert matrices independently, with comparable output RMS; center initial router logits near zero and break exact ties deterministically. Top-2, not Top-1, is the first training baseline.
2. Warm the expert bank with balancing on from step 1; optionally use warmup routing noise or temporary uniform dispatch without locking early specialization. Avoid any training/inference asymmetry at final evaluation.
3. Sweep `lambda_bal in {0, 10^{-3}, 10^{-2}}` and `lambda_z in {0, 10^{-4}, 10^{-3}}` using at least three distinct seeds. Report paired held-out cross-entropy, not only aggregate load statistics.
4. Evaluate a *curriculum* for balance: stronger initially, then taper as expert outputs mature; verify taper does not turn a healthy histogram into collapse.
5. Prefer **dropless** token-choice dispatch in training. For GPU batching, capacity-factor overflow should not silently drop language-model tokens. Hardware **single-token** decoding has no multi-token expert buffer contention: it cannot "drop a token due to expert capacity" unless software itself imposes that behavior.

### 5.3 DeepSeek-V3's auxiliary-loss-free bias control

Let `s_{t,i}` be sigmoid or normalized affinity, and `b_i` a **non-gradient** bias used only to rank experts:

\[
S_t=\operatorname{TopK}_i(s_{t,i}+b_i,k),\qquad
g_{t,i}=\frac{s_{t,i}}{\sum_{j\in S_t}s_{t,j}} \ \ (i\in S_t).
\]

After each training step, estimate global dispatch load `c_i` against `Tk/N`, update

\[
b_i\leftarrow b_i+\gamma\,\mathrm{sign}(Tk/N-c_i).
\]

Overused experts are penalized; underused experts are encouraged, **without adding bias to the selected experts' output mixing amplitudes**. DeepSeek-V3 still uses a small sequence-wise auxiliary balance term, so describing its training as mathematically having *no auxiliary loss whatsoever* would be incorrect [L4]. A clipped/EMA-smoothed proportional update may be useful at small batches, but is **not** presented here as DeepSeek's published exact rule.

**Micro-SLM failure risk:** `N=64` and small effective batch sizes cause noisy counts; a bang-bang bias controller can oscillate or repeatedly revive weak experts without teaching them useful behavior. Sweep controller rate `gamma`, count-EMA horizon and frozen-bias inference settings. If learned selection uses `b_i`, retain the final fixed biases on N64; deleting them at export alters the model and must be a tested ablation. Quantizing router logits/weights also changes discrete decisions near Top-k boundaries.

**Recommendation:** test conventional balance + z-loss first, auxiliary-free **second**, and hybrid controls third. Prefer the simplest mechanism that maintains language quality and consistent utilization across three seeds. Do not claim that better hardware load balance guarantees better N64 inference speed: with serial Top-2 fetches every token still selects two experts, regardless of which experts are loaded.

### 5.4 Monitor beyond average entropy

Record by layer, step and evaluation domain:

- **Token allocation:** `p_i^{load}=c_i/(Tk)`, CV `=\operatorname{std}(p_i)/\operatorname{mean}(p_i)`, `N_{\mathrm{effective}}=\exp[-\sum_i p_i\log p_i]`, Gini, minimum/maximum assignments. Mark **dead** any expert receiving fewer than **1% of its uniform expected assignments** over a representative 100k-token window; report this as a *predefined alert threshold*, not a theorem.
- **Router entropy** `H_t=-\sum_i p_{t,i}\log p_{t,i}` and `H_t/\log N`. High entropy with dead dispatch can coexist if logits tie; do not use entropy alone.
- **Top-k margin:** sorted score gap `\Delta_{t,k}=z_{t,(k)}-z_{t,(k+1)}`. If export perturbation changes every score by at most `epsilon`, a token's selected set is guaranteed unchanged when `\Delta_{t,k}>2\epsilon`. Measure percentage of tokens with fragile margins, not just average gate quantization MSE.
- **Expert skill:** held-out loss stratified by route, grammar/syntax tasks, repeated-token loops, long-dependency probes, language/code domain, and forced counterfactual expert substitutions on a frozen checkpoint.
- **Router stability:** fraction of route IDs changed by re-quantization, perturbations, and adjacent checkpoints; count actual distinct activated experts. Dissimilarity in routes is not automatically bad if loss improves.
- **Quality failures:** degenerate next-token repetition, syntax breakage, inability to close delimiters, noun/verb agreement, punctuation collapse, and prompts where the dense control succeeds but the MoE fails.

## 6. Concrete RDRAM router footprint and resident working set

For the default **eight layers**, INT4 attention at 194.0 KiB/layer and tied 4096×384 INT4 embedding of 768 KiB, the per-model resident ledger is:

| Component | M32-narrow or M32-Q4, 8L | Explanation |
| --- | ---: | --- |
| Attention `Wq,Wk,Wv,Wo` including tile scales/alignment | **1,589,248 B** | 8 × 198,656 B, resident |
| Tied vocab/head lookup | **786,432 B** | Quantized resident matrix, 4096×384 |
| Router `W_r`, INT8 | **98,304 B** | `8×384×32`; per-row scales, biases budgeted in misc |
| KV cache, 384 context, 2 KV heads × 64, INT8 | **786,432 B** | `2×8×384×128` |
| Two 128-KiB expert stage buffers + activation scratch | **327,680 B** | 256 KiB PI double buffer + 64 KiB scratch |
| Two sets of RMSNorm scales / layer | **12,288 B** | `2×8×384×2` bytes |
| Router scalar state, scale tables, directory cache, allocator margin | **49,152 B** | Estimated allowance, implementation must confirm |
| **Working set** | **3,649,536 B = 3.650 MB** | **350,464 B below conservative 4,000,000-B cap** |

The 49,152 B scalar allowance is *not proof* that application heap/VI framebuffer or executable fits there; those must be allocated in the rest of the **8 MiB full system memory**. The resident calculation assumes fast compressed INT4 attention/head kernels that do **not** permanently materialize FP16/INT16 copies. If they do, the budget must be repeated.

**Router-only footprints** (INT8 row-major; exclude scales/bias, which are small): M16=49,152 B, M20=61,440 B, M32=98,304 B, M48=147,456 B, and six-layer M64=147,456 B. The largest 8-layer M64 router would consume 196,608 B. A router is not a negligible zero-byte abstraction.

| Candidate | Full resident MB at context 384 | Full resident MB at context 512 | Fits 4,000,000 B at 512? |
| --- | ---: | ---: | --- |
| M20-Q4 | **3.613** | **3.875** | Yes, ~125 kB slack |
| M32-narrow / M32-Q4 | **3.650** | **3.912** | Yes, ~88 kB slack |
| M48-Q4 | **3.699** | **3.961** | Marginal, ~39 kB slack |
| 8-layer M64-Q4 width-128 | **3.748** | **4.010** | **No** |
| 6-layer M64-Q4 width-224 | **3.102** | **3.299** | Yes |

**Portability warning:** A 512-token context at 8 layers and 2 KV heads raises the KV cache to **1,048,576 B**. Context 512 and extra large tokenizer, debugging, framebuffer, or resident shared FFN can force an explicit trade. If 8192 vocabulary is needed, tied embedding bytes rise from **786,432 B** to **1,572,864 B**, adding ~786 kB; do not keep saying the same topology is “<4 MB resident.” Options include narrower heads, compressed head, reduced context, attention projection paging (increases PI bytes), or fewer layers.

### 6.1 Router arithmetic and numerical bounds

The CPU can evaluate a 384×N INT8 router from a quantized hidden vector and INT8 weights, but the dot product needs at least **signed INT32** accumulation: 384 terms of size 127² can reach 6,193,536, exceeding INT16. Quantize/scale the accumulated logits to a precisely specified integer or FP form *after* the wide accumulation. Bias and gate weight numeric formats, saturating behavior, stable tie-breaking and softmax/sigmoid approximation all need a host bit-exact oracle. At `N=32`, the router is **12,288 multiply-accumulate terms per layer**, comparatively small next to 258,048 weighted FFN terms per expert, but its critical-path decision controls when PI fetches can begin.

### 6.2 Dense always-on shared experts

A DeepSeek-style shared expert can protect language fundamentals [L3], but is not free. A width-64 shared SwiGLU at `d=384` contains `3×384×64=73,728` parameters per layer, or **589,824 total** for eight layers. INT4 payload is ~36 KiB/layer before scales. If **resident**, that is another ~0.29 MiB of model RAM plus small overhead; under the 4 MB cap, M32-Q4 needs a different allocation or moving another tensor out. If **streamed**, it adds ~0.30 MB/token (~25 ms PI-only) to the expert traffic, regardless of routing. Test alternatives: shared FFN on **only two layers**, syntactic dense FFN on the first/last block, a single **tied shared FFN** across layers, and mixed dense/MoE block placement. Compare quality per active byte, and do not call it a complete DeepSeekMoE reproduction when shared experts are reduced or tied.

## 7. Expert weight precision: INT4 versus INT2 versus BitNet b1.58

### 7.1 Quantization and MoE interact in *both* directions

**Pro-sparsity hypothesis [H]:** Some experts process narrower token distributions, potentially reducing activation variance and allowing coarser expert-specific weight scales. Routed parameter redundancy may permit quantization errors to be learned around if the model is trained with quantization in the loop.

**Anti-sparsity mechanisms [L6, H]:**
1. Each expert observes **fewer samples**, so gradient estimation and scale calibration are noisier.
2. The router can overfit a tiny quantization-induced advantage in some experts, accelerating starvation of others.
3. An expert's weight error propagates through the next layer into **hard routing changes**, which may be far more discontinuous than ordinary dense hidden-state perturbations.
4. Dynamic quantization error depends on token/expert correlation; calibration based on aggregate perplexity overweights popular experts.
5. Exact INT2 and packed-ternary **decoders on the N64 RSP may cost more cycles per weight** than nibble unpack. Low PI bytes do not ensure low critical-path time.

MoEQuant [L6] reports severe degradation in post-training MoE quantization from inter-expert sampling imbalance and intra-expert correlations; its context is larger pretrained MoEs, but it directly refutes the unsupported rule “MoE always tolerates lower precision better.” **No robust published micro-SLM result establishes whether a 20M–50M sparse MoE beats a matched dense INT4 model when its experts are trained natively at 2 or 1.6 physical bits.**

### 7.2 Training regimes must be named accurately

| Path | Training model | Deployed bits | Intended use and caveat |
| --- | --- | --- | --- |
| FP16/BF16 master → INT4 PTQ | Full-precision pretrained weights, then calibrate | 4 | Control, cheap conversion; less faithful than QAT at extreme bits |
| **INT4 QAT** | Master FP weights + quantized forward/STE, exact export scales | 4 | **P0 quality/engineering baseline** |
| **Native INT2 QAT** | Four signed/affine codes in quantized forward from early training | 2 | P1; precision-capacity frontier, not automatically high quality |
| **Native ternary QAT** | BitNet-like weight absmean quantization and INT8 activations with STE | 1.600 using five trits/byte | P1; requires physical RSP decode benchmark |
| QuIP#/AQLM PTQ | Transforms/codebooks after pretrained full-precision weights | ~2+ metadata | Reference quality comparison; RSP decode/DMEM cost may be prohibitive |

QuIP# and AQLM are **not** interchangeable with BitNet pretraining. ParetoQ finds a sharp representation-change regime at ≤2 bits and promising ternary/INT2 size-quality tradeoffs [L8], but most reported methods include continued adaptation of larger pretrained checkpoints; that is **not direct evidence for training our sub-50M MoE from random initialization**. Kumar et al.'s precision scaling laws [L9] predict effective-capacity penalties under lower training precision; the predictions are not calibrated to Top-2 × 32 tiny FFNs on the RSP.

### 7.3 Weight, activation and router quantization contracts

For full-precision master expert weights `W` in host training:

\[
s_{W,\mathrm{INT4}}=\max|W_{\rm tile}|/7,\quad
Q_4(W)=\operatorname{clip}\left(\operatorname{round}(W/s_W),-7,7\right),
\]
\[
\tilde W = W+\operatorname{stopgrad}(s_W Q_4(W)-W).
\]

This symmetric 15-level INT4 example intentionally leaves code -8 unused; asymmetric or full 16-code alternatives are separate ablations. At INT2, using `\{-2,-1,0,1\}` rather than a symmetric sign set changes zero point, dynamic range and scaling: **specify all four code meanings** before kernel design. The above identity-STE is only one gradient surrogate; clip-aware STE and learned scale gradients must be explicitly compared.

For BitNet-like ternary weights the basic paper quantization uses **absmean**, not absmax:

\[
\gamma_W=\operatorname{mean}|W|,\qquad
Q_T(W)=\operatorname{clip}(\operatorname{round}(W/\gamma_W),-1,1).
\]

Per-tile weight absmean scaling is a Tensor64 adaptation that changes optimization and deployment metadata. Activations use per-token **absmax** to signed INT8, not weight absmean. Pack five trits encoded as `w+1 \in \{0,1,2\}` into one byte. Values 243–255 are invalid for a 5-trit block; row padding, exact codebook, scale precision and rounding must be validated against an integer oracle [P4]. Never use “1.58 b/w” as if it meant 1.58 *physical packed* bits/weight under this codec.

Keep **shared attention and tied head at INT4 initially**, expert bodies at matched INT4/INT2/ternary, and **router at INT8 plus wide accumulation**. This minimizes the number of simultaneously changed training invariants. Once a native expert path passes, independently test attention/head INT3/INT2, router INT16 versus INT8, activation rounding and scale grouping. A blanket conversion of everything to ternary is not a useful first MoE ablation.

### 7.4 When does lower precision win?

The objective must measure **quality at matched packed ROM bytes and wall-clock inference**, not nominal bits alone. A simplified model can expose the competing factors:

\[
\min_{L,d,N,f,k,b,C} \ \mathcal L_{\rm heldout}
\]
\[
\text{s.t. } B_{\rm ROM}\le64{,}000{,}000,\ \
B_{\rm resident}\le4{,}000{,}000,\ \
t_{\rm decode,critical}(L,d,N,f,k,b,C,\mathrm{schedule})\le t_{\rm target},
\]
\[
P_{\rm effective}=P_{\rm dense,resident}+\eta_b\,\eta_{\rm route}\,P_{\rm routed}
\quad\text{(heuristic, not a fitted scaling law)}.
\]

`eta_b` is a precision-dependent effective-capacity multiplier and `eta_route` represents routing/training utilization; both must be **estimated from controlled experiments**, never assigned invented constants. The active compute constraint also limits `k f`. Under a byte-fixed change from INT4 to INT2, doubling `f` doubles active arithmetic even though transferred bytes may remain similar. The winner could be INT4 *because compute dominates*, INT2 *because transfer dominates*, or ternary *only if its exact RSP decoder is both cheap and accurate*.

## 8. Looped/recurrent variants: attractive but different topology

Tensor64's [looped-core study](2026-10-10_looped_recurrent_transformers.md) shows why a compact shared-depth core can be more PI-efficient than streaming distinct dense blocks. A recurrent MoE can reuse **attention weights and layer identities** across multiple virtual steps, but routing on each iteration generally observes a different hidden state. It may pick a *different expert*, so neither expert bytes nor PI reads automatically amortize across steps. A physically cached expert remains reusable only if that exact expert ID is chosen again; an expert hit-rate claim must include observed routing transitions.

Propose a separate **R-MoE-4×3** experiment [H]: four physical `d=384` blocks iterated three times (effective depth 12), each with 16–32 small experts and a small iteration embedding to disambiguate virtual depth. At Top-2, `f=224` and no expert residency, the **12 FFN invocations still stream `12×2×130,816 ≈ 3.140 MB/token`**, not the four-block `1.047 MB` one might incorrectly claim by counting unique weights only once. To achieve a single-read factor, cache all active experts needed across iterations or demonstrably predict the next expert IDs. Compare two recurrent alternatives:
- **R-MoE baseline:** fixed shared weights with true routing every iteration, no cache-policy changes to mathematics; log expert re-use and demand misses.
- **Loop + small routed adapters:** resident dense/recurrent core with per-iteration low-rank adapters in ROM, avoiding full FFN rereads. This is a different *architecture*, not a compressed equivalent of a DeepSeek-style MoE.

Prioritize recurrence only after a matched-parameter native dense or MoE quality baseline demonstrates that tied depth does not degrade the project's syntax, factuality and coherent long continuation targets.

## 9. Reproducible research and hardware evaluation program

### 9.1 Training matrix, controlled stage gates

| Stage | Models | Control | Go/no-go evidence |
| --- | --- | --- | --- |
| A. Pipeline oracle | One M16 INT4 Top-2 | FP32 logits, software packing oracle | Same token logits within declared quantization tolerances; exactly computed ROM/RAM sizes |
| B. Router stability | M16, M20, M32-narrow; 3 seeds | Identical tokenizer/data/tokens/optimizer, balance/z-loss sweep | No unreported dead experts, smooth validation loss, no syntax collapse |
| C. Expert granularity | N=8,16,20,32,64 at matched total params and then matched active `kf` | Rebudget `f`; separately Top-1/Top-2/Top-4 | Held-out CE, syntax, load CV, active bytes, total ROM bytes |
| D. Quantization | Fixed M20 and M32 architectures; INT4 vs INT2 vs ternary native-QAT; PTQ controls | Same corpus, master optimizer, evaluation | Pareto of loss, ROM, top-k stability, packed decode cycles |
| E. Shared expert | None, resident, streamed, first/last-layer only, recurrent shared | Same active byte budget | Grammar/long-context uplift exceeds additional resident/PI costs |
| F. Physical | Exact trained INT4 Top-2 M20 first | Hardware oracle + replayable sequence and raw timing | Bit-exact outputs, PI MB/token, CP0/tok, RSP/SP utilization, throughput; reproducible package |
| G. Capacity stretch | M32-Q4, M48-Q4, 6L M64 | Compare quality vs 20-expert micro baseline | Improvement on held-out tasks at equal active compute/PI time and acceptable memory |

Avoid tuning on a single friendly text corpus: use the same tokenizer and a held-out mix of TinyStories, simple nonfiction, code-like delimiters, long-range agreement, and natural prompt completions. **Training from scratch** means random initialization of the tested topology with training-time quantization simulated as defined; do not label continued training of pretrained BF16 experts as from-scratch QAT.

For triage, 50M–100M tokens can catch catastrophic routing collapse, but cannot establish converged model quality. Use intermediate checkpoints and **matched token exposure** (e.g. 100M, 500M, 2B), then compare matched **training FLOPs** as a separate axis. Distinguish fixed *global* token count from fixed *per-expert* exposure. A tiny 2k-token training run is a gradient/shape smoke test, never a valid language-quality comparison.

### 9.2 Required evaluation tables

Every variant must report: parameter count broken into experts/attention/head/router/shared; physical packed bytes including scales/headers/alignment; flat ROM image size; resident working-set bytes *with context and OS reserve specified*; expert count and Top-k per layer; exact useful and wasted cartridge bytes/token; latency median/p95 plus physical CP0 ticks; PI busy fraction and effective MB/s; RSP/SP/CPU time; effective activated expert width and MACs; training tokens/compute; mean/stdev validation CE over seeds; length-normalized repetition/syntax metrics; and layer-wise routing utilization/entropy/dead-expert counts. Keep **physical**, **emulator**, **host** and **analytical** timings separately labeled.

### 9.3 Acceptance tests and exact ledger implementation

A minimal host-side ledger can be implemented without training the full model:

```python
from math import ceil
def align(x, a=256): return (x+a-1)//a*a
def matrix_bytes(m, n, fmt):
    payload = {
        "int4": ceil(m*n/2),
        "int2": ceil(m*n/4),
        "ternary5": m*ceil(n/5)
    }[fmt]
    scales = 2*ceil(m/8)*ceil(n/64)
    return align(payload+scales)
def expert_bytes(d, f, fmt):
    return align(64 + 2*matrix_bytes(f,d,fmt)
                    + matrix_bytes(d,f,fmt))
def expert_traffic(L,k,d,f,fmt):
    return L*k*expert_bytes(d,f,fmt)
assert expert_bytes(384,224,"int4") == 130816
assert expert_traffic(8,2,384,224,"int4") == 2093056
assert expert_bytes(384,144,"int4") == 84224
assert expert_traffic(8,2,384,144,"int4") == 1347584
```

**Porting checks**: round-trip each packed tile; canary rows containing all minimum/zero/maximum codes; deterministic router tie cases; 16-bit output saturation canaries; independently reconstitute full int32 dot product; no DMA use-after-free; no stale CPU DCache alias; no command completion inferred from an emulator-only path; physical latency with matched serialized input tokens. If the Python oracle and console diverge, block quality claims until the byte/numeric contract matches. Reserve any new experiment outside production benchmark IDs to avoid altering previously accepted hardware evidence.

## 10. Decisions, uncertainties and next actions

**P0 research choice:** M20-Q4 Top-2, `8L/d384/f224/V4096/context384`. It is a tractable **46.07M-parameter micro-MoE** and has ~2.09 MB of FFN traffic/token. Keep INT4 shared attention and head resident. First test standard auxiliary balance + router z-loss with three seeds. Compare M16-Q4 as a more heavily trained-expert control and M32-narrow-Q4 as a quality-vs-traffic control at almost the same parameter count.

**P1 precision choice:** Use **native INT4 QAT** first, then the same M20 and M32 architecture in native INT2 and BitNet-like ternary. Only after isolating quantization error and measured RSP decode cost test expansion of expert width at fixed cartridge bytes. A lower-bit parameter count alone is not a victory.

**P1 routing choice:** Compare Top-1, Top-2 and Top-4 only with activated capacity controlled. Auxiliary-free DeepSeek routing belongs in the experiment matrix but not in the initial must-work path. Characterize count oscillation and inference-time fixed biases.

**P1 systems choice:** Build a ROM directory → PI → two 128-KiB staging buffers → SP DMA → RSP GEMV physical probe before accepting any token/s estimate. Differentiate exact-demand reads from predicted hits and wrong speculative prefetches. Measure whether small expert reads retain the accepted 11.982 MB/s ceiling.

**P2 architecture choice:** Evaluate a tiny shared grammar FFN, and a tied-depth recurrent MoE, only if data shows syntax failures or if the quality-per-byte frontier warrants them. Do not silently introduce a shared FFN without revising the ledger.

### Highest-risk unresolved questions

1. Will 144–224-wide SwiGLU experts at `d=384` learn syntactic primitives under Top-2 routing, or does a shared/dense low-layer FFN prove necessary?
2. Does 32-expert segmentation outperform 16/20 at **equal activated FFN width** after enough pretraining tokens to specialize?
3. Does auxiliary-free bias selection at tiny micro-batches oscillate, and what fraction of inference routes change under INT8 router export?
4. Can PI expert bursts attain near 11.982 MB/s under real layer dependencies, or do startup gaps and RDRAM contention dominate?
5. Does ternary 5-trit decompression run fast enough on 4-KiB DMEM/IMEM to justify its 20% physical byte reduction against aligned 2-bit codes?
6. Does native INT2/ternary *from scratch* preserve long-range grammar at the same **total bytes, training compute and end-to-end physical speed** as INT4?

**Decision policy:** Prefer actual held-out model quality, then bit-exact console correctness, then measured token latency and memory, and only then speculative capacity advantages. Higher count of cold experts in ROM is not automatically better language capability.

## Bibliography and provenance

### Peer-reviewed and preprint literature

- **[L1]** William Fedus, Barret Zoph, Noam Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*. JMLR **23** (2022), arXiv:2101.03961. https://arxiv.org/abs/2101.03961
- **[L2]** Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. *ST-MoE: Designing Stable and Transferable Sparse Expert Models*. arXiv:2202.08906 (2022). https://arxiv.org/abs/2202.08906
- **[L3]** Damai Dai et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*. ACL 2024, pp. 1280–1297, DOI:10.18653/v1/2024.acl-long.70. https://aclanthology.org/2024.acl-long.70/
- **[L4]** DeepSeek-AI et al. *DeepSeek-V3 Technical Report*. arXiv:2412.19437 (2024). https://arxiv.org/abs/2412.19437
- **[L5]** Niklas Muennighoff et al. *OLMoE: Open Mixture-of-Experts Language Models*. arXiv:2409.02060 (2024). https://arxiv.org/abs/2409.02060
- **[L6]** Zhixuan Chen, Xing Hu, Dawei Yang, Zukang Xu, Xu Chen, Zhihang Yuan, Sifan Zhou, Jiangyong Yu. *MoEQuant: Enhancing Quantization for Mixture-of-Experts Large Language Models via Expert-Balanced Sampling and Affinity Guidance*. ICML 2025, PMLR **267**:8245–8260. https://proceedings.mlr.press/v267/chen25aa.html
- **[L7]** Shuming Ma et al. *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*. arXiv:2402.17764 (2024). https://arxiv.org/abs/2402.17764 ; see also Hongyu Wang et al., *BitNet: 1-bit Pre-training for Large Language Models*, JMLR **26** (2025), https://jmlr.org/papers/v26/24-2050.html
- **[L8]** Zechun Liu et al. *ParetoQ: Scaling Laws in Extremely Low-bit LLM Quantization*. arXiv:2502.02631 (2025). https://arxiv.org/abs/2502.02631 ; https://pytorch.org/blog/paretoq-scaling-laws-in-extremely-low-bit-llm-quantization/
- **[L9]** Tanishq Kumar, Zachary Ankner, Benjamin F. Spector, Blake Bordelon, Niklas Muennighoff, Mansheej Paul, Cengiz Pehlevan, Christopher Ré, Aditi Raghunathan. *Scaling Laws for Precision*. arXiv:2411.04330 (2024). https://arxiv.org/abs/2411.04330
- **[L10]** Xu Ouyang et al. *Low-Bit Quantization Favors Undertrained LLMs: Scaling Laws for Quantized LLMs with 100T Training Tokens*. arXiv:2411.17691 (2024). PTQ-oriented complementary warning. https://arxiv.org/abs/2411.17691
- **[L11]** Albert Tseng et al. *QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks*. ICML 2024, PMLR **235**, https://proceedings.mlr.press/v235/tseng24a.html ; Vage Egiazarian et al., *Extreme Compression of Large Language Models via Additive Quantization*, ICML 2024, PMLR **235**, https://proceedings.mlr.press/v235/egiazarian24a.html

### Local platform sources and exactly identified evidence class

- **[P1] Hardware implementation analysis, not physical banking benchmark:** `docs/research_notes/2026-10-10_sc64_512mb_hardware_banking.md`. Source-level SC64 64-MiB SDRAM, mapped ROM and lack of bank-switch registers. Expanded corpus SC64 technical index, pinned gateware `a1e7996d2cbece686820a5c785029c68514f17b0`, `n64_pi.sv` / `memory_sdram.sv`. No external SD streaming is used in this design.
- **[P2] Tensor64 physical measurement and calibration:** `docs/N64_NATIVE_HYPER_OPTIMIZED_ARCHITECTURE_SPECIFICATION_2026-10-09.md`, `docs/PI_RESEARCH_PHYSICAL_SYNTHESIS_2026-10-05.md`, `codesign/configs/evidence/rev4-accepted-scopes.json`. **11.982 MB/s** is a favorable sustained PI observation, not MoE read-path measurement.
- **[P3] Existing approved architecture proposal, not verified MoE output:** `docs/T64_Q1_QUALITY_VARIANT_SPEC_2026-10-10.md` and `docs/USER_REQUIREMENTS.md`. Quality-first target 1–2 tok/s, 512-wide 10-layer dense baseline, memory/residency policy and physical validation ladder.
- **[P4] Numerical research and emulator-only ternary probe:** `docs/research_notes/2026-10-10_bitnet_ternary_simd.md` and `docs/research_notes/2026-10-10_ternary_rsp_decode_probe.md`. Exact base-3 packing and RSP pseudocode; **no accepted physical ternary decoder throughput** yet.
- **[P5] Source navigation/evidence policy:** `/Volumes/NVM/n64-research/AGENTS.md` and `skills/n64-pi-dma-analysis/SKILL.md`, `skills/n64-summercart64/SKILL.md`. The standalone reference corpus is local/private in portions; this report contains original synthesis and public bibliographic links, not copied proprietary manuals.

**Provenance statement:** all proposed MoE topologies, byte ledgers, routing sweeps and scheduling methods in this document are **Tensor64 design hypotheses or exact arithmetic under stated assumptions**. Literature results concern much larger models unless otherwise marked. Nothing here should be promoted as empirically optimal before matched pretraining and physical-console validation.
