# Independent architecture red-team and N64 compute model

## Summary

Residency is promising, but does not establish the latency winner. **MEASURED-PHYS:** archived INT4 dot fixtures imply about **100–134 MMAC/s**, including unpack/SP-DMA/dispatch but excluding trained scale application. **HYPOTHESIS:** CPU scale epilogues can consume comparable time. The strongest next physical measurement is a complete resident recurrent block, including scales, attention and nonlinearities.

**ANALYTIC:** G3/full-head traffic is **10.570 MB/token**, G11/full-head **12.419 MB/token**: PI floors are **756 ms** and **888 ms** at the owner’s **MEASURED-PHYS planning rate 13.99 MB/s**. **HYPOTHESIS:** resident INT4/FFN1024 with a resident factorized head spans **364–783 ms/token**; larger mixed INT3 spans **642–1407 ms**. These are extrapolated scheduling envelopes, not console throughput measurements or confidence intervals.

The queue’s shared-loop KV and full tied head differ from proposed factorized-head budgets. **ANALYTIC:** halving the existing G3 KV allocation frees **128 KiB**, not enough to admit its full head unchanged. A resident small core may accommodate the full head if other live buffers fit.

Undertraining is plausible, but data distribution, recurrent capacity, quantization and evaluation can independently dominate. Tiny canaries do not rank mature architectures; they can still expose instability. Keep the current queue, then prioritize checkpoint-based head/precision ablations, teacher/data controls, and a bounded MoE/Engram comparison. English/facts/reasoning only.

Scope: documentation and offline inspection only; no inference launch, GPU, console, queue or run changes. All proposed experiments remain recommendations.

## Evidence and assumptions

Labels apply to every numeric cell in a table through its class column/header. **ANALYTIC** includes documented specifications and arithmetic; **HYPOTHESIS** marks unvalidated rates, costs and extrapolated latency. Artifact names, dates, revisions and identifiers are locators.

| Evidence | Class | Exact locator and limitation |
|---|---|---|
| RSP clock 62.5 MHz; eight 16-bit lanes; DMEM/IMEM each 4 KiB; ideal 500 MMAC/s | ANALYTIC, vendor specification | Corpus source ID `sgi-n64-rsp-programmers-guide-v1.1-1996`, SGI guide architecture pp. 23–31, DMA pp. 96–97, instruction reference. Nominal issue ceiling, not sustained throughput. |
| 4,194,304 MACs / median 1,976,643 Count ticks; about 99.47 MMAC/s; concurrent/serial 0.893885 | MEASURED-PHYS raw counters; ANALYTIC conversion | [flush re-audit](2026-10-13_physical_G3_INT4_ROM_SRAM_flush_reaudit_v1.json), `explicit_rspq_flush`; original SRAM rows independently inspected. ROM `488c968b…`, SRAM `663cb5df…`. Repeated tiny unsigned-dot fixture. |
| GEMV 0.350–0.390 Count ticks/MAC; approximately 120–134 MMAC/s | MEASURED-PHYS counters; ANALYTIC conversion | Private capture `20261010-085616--0700-u23-q1-probe/telemetry.txt`, `U23_GEMV`; ROM ID `60aa53c65…`. Best-of-repeat timing, nominal clock; no trained scales. |
| PI planning 13.99 MB/s, PWD=5; production 11.98 MB/s, PWD=7; heap peak 7.78 MB with 4.23 MB group | MEASURED-PHYS | [principal assessment](2026-10-13_principal_architecture_assessment_and_long_queue_v1.md), PI reproduction section; [heap audit](2026-10-12_physical_g3_int4_heap_highwater_v1.json). Group probe, not complete inference. |

Source snapshot: `cc21095089a51c6fe483ba8000300eea5dc5b4ac`. Arithmetic worksheet, not a newly fitted simulator; no held-out validation. Important audit defect: `u23_q1_probe.c:run_u23_part_a` overwrites group outputs and only checks numeric equality when `groups==1`; its larger-shape `verify=1` does **not** prove full GEMV correctness.

## Compute model

**ANALYTIC:** INT4 storage is `W*(1/2+2/512)`; proposed INT3 is `W*(3/8+2/512)`, retaining the FP16 tile scale. `rsp_gemv_i4v.S:unpack_4words` spends roughly twenty-four vector decode operations per sixteen vector products, before accumulator extraction. Thus ideal MAC issue throughput substantially overstates useful throughput. VMULF/VMACF are fractional operations; VMUDN/VMADN are partial-product operations, not interchangeable FP16 arithmetic. Existing unsigned INT4 dots use VMUDH/VMADH plus CPU zero-point correction and scale accumulation.

**HYPOTHESIS:** use INT4 **100–134 MMAC/s** for dots including unpack/SP DMA; INT3 **55–95 MMAC/s** pending an actual packing/kernel contract. Include **30–90 CPU cycles per row/group partial** for correction, scale decode, conversion and accumulation. At **ANALYTIC nominal CPU 93.75 MHz**, effective linear throughput including this serial scale cost becomes **40–80 MMAC/s INT4**, **30–64 MMAC/s INT3**. Lower bits save bytes, not necessarily cycles.

| Operation per effective layer/token | ANALYTIC work/storage | HYPOTHESIS placement and time |
|---|---|---|
| Attention, hot KV=128, eight Q/two KV heads, head width=64 | 131,072 MACs; unique KV scan 32 KiB INT8 or 64 KiB FP16; naive head-wise reads multiply traffic by four | RSP tiled QK/AV, reuse KV across GQA heads: 0.66–1.64 ms including widening/DMA at assumed 80–200 MMAC/s. CPU fallback INT8 roughly 8–28 ms; FP16 software conversion may add 10–50 ms. |
| RMSNorm, twice, d=512 | roughly 4d scalar arithmetic operations plus reciprocal square root | CPU initially; 0.05–0.3 ms; RSP reductions only after numerical contract exists. |
| RoPE | 320 rotated pairs with fresh Q/K; 256 when K shared | CPU with resident/precomputed trig table; 0.03–0.2 ms. No per-token trigonometric calls. |
| Attention softmax | 1024 scores/exponentials | CPU max/sum and LUT exponential, 0.1–1 ms; RSP LUT possible later. |
| SwiGLU | 3dF MACs in projections; F sigmoid/product elements | Projections RSP; CPU LUT SiLU initially, 0.1–1 ms for F=1024–2304; libm can be much slower. |
| Full head vs rank-128 | 4.194 vs 1.114 MMAC; 2.114 vs 0.561 MB INT4 | RSP dots 31–42 vs 8–11 ms; CPU scales 21–63 vs 6–17 ms; full streamed head adds 151 ms PI, rank streamed adds 40 ms. Greedy argmax CPU; sampling needs separate CPU softmax. |

**ANALYTIC:** queue geometry has twelve effective layers, shared-loop KV, width **512**, vocabulary **8192**. With `U` unique layers and FFN width `F`, linear MACs are `12*(524288+1536F)+131072U+head`; attention adds **1.573 MMAC/token**. Reusing KV changes the model and saves K/V projections, not repeated Q/attention.

The following assumes proposed RSP INT8 attention and resident factorized heads for resident/hybrid rows. CPU column includes scales plus **HYPOTHESIS 24–96 ms/token** other work. Wall envelope is `[max(PI,RSP_low+CPU_low), PI+RSP_high+CPU_high]`: optimistic PI overlap versus serial PI. CPU/RSP scale barriers follow current source; improving them could beat this envelope.

| Candidate | ANALYTIC linear MMAC; PI MB/token; PI ms | HYPOTHESIS RSP / CPU / wall ms/token | ANALYTIC resident payload; binding hypothesis |
|---|---|---|---|
| G3: two groups, two physical layers, three loops, F2304 | 53.477; 10.570; 756 | 407–554 / 291–898 / **756–2208** | 4.227 MB group + 128 KiB INT8 KV; PI first, CPU scales at pessimistic end |
| G11: two groups, three physical layers, two loops, F1792 | 44.302; 12.419; 888 | 338–463 / 246–761 / **888–2111** | 5.152 MB group + 192 KiB KV; PI first, CPU scales secondary |
| Resident: one group, three physical layers, four loops, F1024 INT4 | 26.673; 0.002; <1 | 207–286 / 157–496 / **364–783** | 3.368 MB core + 0.561 MB head + 96 KiB KV; RSP/CPU |
| Same, F1792 INT3 FFN, INT4 attention/head | 40.829; 0.002; <1 | 414–698 / 228–708 / **642–1407** | 4.120 MB core + 0.561 MB head + 96 KiB KV; INT3 unpack/RSP, CPU |
| G11 resident attention, grouped streamed F1792 INT4, rank head | 41.222; 8.324; 595 | 315–432 / 230–714 / **595–1741** | 1.981 MB attention + 4.161 MB retained FFNs + 0.561 MB head + 192 KiB KV; PI/CPU; tight memory |

**ANALYTIC:** embedding fetch uses about **2 KiB** in existing tiled layout; contiguous repacking could reduce it to **256 B codes plus 16 B scales**. Queue L35 instead quantizes its entire core: **3.874 MB** with an INT4 head assumed. Its corresponding **HYPOTHESIS** wall envelope is **662–1461 ms**. KV figures exclude scale metadata and working buffers. Keeping the full resident head adds **1.552 MB** and **3.080 MMAC/token**, roughly **HYPOTHESIS 38–77 ms**. Queue resident jobs therefore need their own ledger. **HYPOTHESIS:** without RSP attention, replace its **8–20 ms/token** with roughly **100–340 ms CPU**. FP16 KV doubles cache bytes and CPU conversion can add **120–600 ms/token**.

**ANALYTIC:** SP weight/partial traffic lower bounds are approximately **30/25/15/19/23 MB/token**, respectively; CPU reads and PI writes add traffic. **HYPOTHESIS:** RDRAM becomes binding if composed service cannot sustain roughly **70–90 MB/s** during RSP work. No measured composed-bandwidth guarantee supports ruling that out. Hybrid FFNs must survive recurrent passes: otherwise its FFN traffic doubles to **ANALYTIC 16.645 MB/token**. Existing G3 heap frees only **ANALYTIC 128 KiB** at the shorter KV target.

### Highest-value physical microbenchmark — specification only

**HYPOTHESIS protocol:** a resident decode-shaped block: d512, eight Q/two KV heads, F1024 INT4, **128-token INT8 KV**, all seven projections, trained FP16 tile scales, dynamic INT16 activation conversion, CPU epilogues, RMSNorm/RoPE/softmax/SwiGLU/residuals. Execute **three distinct physical blocks × four loops**, sharing only loop-first KV as the trainer does. Prepopulate the full KV window from a fixed prefix; warm once; measure **sixteen rolling token steps**, alternate CPU-attention and RSP-attention implementations. Keep weights resident, PI disabled, DMA buffers aligned **64 B**, guards and cache writeback/invalidation explicit. Flush before asynchronous RSP work. Save raw Count endpoints separately for dots, SP DMA, scale epilogues, attention/nonlinearities and complete step; report high-water, saturation and logits against the same packed host arithmetic oracle. No logging inside timing windows. Pin console/cart, ROM/ELF/source/toolchain hashes and Count calibration. This resolves both architecture-shaped compute and expensive CPU handoffs; no run is authorized here.

## Falsifiable red-team

All failure modes below are **HYPOTHESIS**, not findings about completed queue results.

| Claim | How it could be wrong | Falsifying/discriminating test |
|---|---|---|
| Undertraining dominates | Corpus contains language but insufficient factual signal | Matched continuation on grounded facts versus unchanged corpus; held-out fact accuracy |
| Undertraining dominates | Shared depth saturates unique capacity | Compare queued unique-depth and recurrent loss curves at matched FLOPs |
| Undertraining dominates | Token fragmentation wastes effective context | Compare word-normalized loss and bytes generated at matched training bytes |
| Undertraining dominates | Quantization causes late collapse | Compare same checkpoint before QAT, fake quant and packed arithmetic |
| Undertraining dominates | Optimizer/data-boundary/leakage defect limits learning | Source-disjoint document eval; boundary audit; small clean optimizer control |
| Resident core wins | CPU epilogues erase PI savings | Complete-block timed attribution above |
| Resident core wins | Repeated passes reread weights through SP DMA | Compare measured RSP/SP occupancy against the traffic ledger |
| Resident core wins | Shared KV impairs refinement | Same weights/training budget with independent versus shared-loop KV |
| Resident core wins | Narrow FFN loses factual capacity | Compare queued small/big resident versus streamed controls at matched compute |
| Resident core wins | Head/buffers break residency | Complete live-memory ledger; allocator high-water including head and sampling |
| MoE low priority | Dense baseline delays sparse capacity learning | Matched-active-MAC expert continuation versus dense control |
| MoE low priority | Earlier router drops caused failure | No-drop inference; report per-expert exposure and training drop rates |
| MoE low priority | Small experts fit the PI/compute envelope | Compare active-byte quality frontier using narrow experts |
| MoE low priority | Temporal routes permit reuse | Replay held-out route traces; measure hit rate and wasted prefetch bytes |
| MoE low priority | Experts specialize facts cheaply | Domain-held-out factual scores and shuffled-router causal control |
| Engram low priority | Prior negative ablation was undertrained | Matched mature backbone with sufficient table updates |
| Engram low priority | Hash collisions destroyed signal | Collision-stratified scores; larger/multiple-hash table control |
| Engram low priority | Gate/injection hid useful retrieval | Retrieved-vector swap/zero controls and gate statistics |
| Engram low priority | Deterministic lookup is unusually cheap here | Replay real token-key traces with byte/latency ledger |
| Engram low priority | Evaluation missed rare facts/local dependencies | Frequency-stratified fact tests, paraphrases, train-disjoint entities |
| First recipe is right | Token budget exceeds useful data diversity | Document-deduplicated versus repeated-data learning curves |
| First recipe is right | Context mismatch rewards unavailable history | Same checkpoint evaluated with runtime-window masking |
| First recipe is right | Late QAT cannot adapt recurrent dynamics | Equal-token early/ramped versus late-QAT continuation |
| First recipe is right | Large batch has too few optimizer updates | Equal-token smaller-batch continuation; compare loss and quality |
| First recipe is right | Fixed tokens unfairly compare tied/unique capacity | Report active FLOPs, unique parameters, expert exposure and GPU-hours |
| Locked eval suffices | Sampling error changes pass/fail | Blind paired expanded holdout with confidence intervals |
| Locked eval suffices | Repeated tuning leaks locked prompts | Keep locked set; add sealed source-disjoint confirmation set |
| Locked eval suffices | Fluency hides wrong facts | Exact factual scoring, abstention and contradiction checks |
| Locked eval suffices | Short outputs miss recurrent degeneration | Longer-window rolling generations and context-shift probes |
| Locked eval suffices | Host fake-QAT differs from runtime | Packed-arithmetic autoregressive replay, identical decoding settings |

**HYPOTHESIS verdict:** keep the queued recipe as a baseline, not an optimum. **ANALYTIC:** it uses sequence length **256** and QAT for the final **25%**, versus runtime KV **128**; test that mismatch and QAT onset separately. The recipe’s **1B tokens** is **40–100 tokens/unique parameter** for the requested **10–25M** range. The INT3 queue currently lacks a target export path; every INT3 latency here is speculative. That token budget is not intrinsically inadequate; recurrent active compute and data quality matter. [Chinchilla](https://arxiv.org/abs/2203.15556) studied substantially larger models, so its allocation law is a prior, not this model’s optimum. **ANALYTIC:** the locked **48×128** test contains at most **6144 output tokens**; if coherence were **70%**, binomial standard error is about **6.6 percentage points**, before correlated prompts/judge error. Use it as a screening gate, not final acceptance.

## Higher-upside ideas and costs

Numeric budgets are **ANALYTIC**; unmeasured quality, training time and acceptance are **HYPOTHESIS**. PI denotes incremental cartridge bytes per emitted token unless a total is specified.

| Idea | Bytes/token and RDRAM | Compute / training cost and decisive limit |
|---|---|---|
| Local Qwen distillation | ΔPI=0; ΔN64 RAM=0 | Sequence distillation preserves the frozen student tokenizer; teacher-token KL is incompatible without alignment. Student continuation 100M tokens; teacher N tokens costs N/q seconds at measured future teacher rate q. Reuse the existing service; no second resident model. |
| Grounded synthetic simple-English facts | ΔPI=0; ΔRAM=0 | 1M teacher tokens plus 100M mixed student tokens; source-verifiable facts, paraphrase/entity holdout. Teacher fluent errors must be filtered. |
| Speculative/lookahead decoding | Target PI B/A per accepted token, plus draft bytes; A=2 implies G3 5.285 MB before draft/waste | Four-token verification multiplies target MACs roughly fourfold; draft+tentative KV ~0.1–0.8 MiB. Zero training for n-gram draft; learned draft adds training. At A=2, target MAC/token roughly doubles. Worth testing only when PI dominates and tiled batch reuse works. |
| Activation/KV quantization | ΔPI≈0; G3 KV INT8 128 KiB versus FP16 256 KiB; INT4 64 KiB before metadata | INT16→INT8 activations halve activation DMA, not weight DMA; widening/dequant costs extra instructions. Packed replay first; 50M-token recovery only if needed. |
| Layer-wise mixed precision | G3 INT4 attention/head + INT3 FFNs: total PI ~8.800 MB versus 10.570 MB; group shrinks ~0.885 MB | Same MACs, slower unpack possible; 50–100M-token QAT continuation. Keep sensitive Q/K/head high precision; rank layers by activation/logit error. |
| Cache hot embedding/head rows | Cache 512 contiguous full-head rows: ~132 KiB; exact full-head PI saves ~0.132 MB/token; embedding savings depend on hit rate | Head MAC count unchanged; no training. Embedding lookup is tiny versus scanning every head row; cache alone does not justify a shortlist. |
| SDRAM expert banks/prediction | Resident small core plus three pools ×32 experts, F128, Top2: bank 9.511 MB, PI 0.594 MB/token, retained experts 0.594 MB + staging | Adds 4.719 MMAC/token plus router; route once per physical layer and reuse across loops. Correct-prefetch probability p gives traffic approximately B(2-p) if wrong sets fetched too. Pilot 100M tokens; no final rejection solely from cold-expert exposure. |
| Token-hashed conditional memory | Example 1 KiB lookup/token; 8 MiB cartridge table; ~0.1 MiB RAM | Example projection ~0.131 MMAC; 100M-token continuation. Collision, gate and lookup-shuffle controls required. |

Upstream checked **2026-10-14 UTC**: [TinyStories](https://arxiv.org/abs/2305.07759) supports simple-language curriculum, not factual reliability; [MiniLLM, pinned paper version](https://arxiv.org/abs/2306.08543v5) motivates distillation; [speculative decoding](https://arxiv.org/abs/2211.17192) requires cheaper verification, not just acceptance. [KIVI](https://github.com/jy-yuan/KIVI) has GQA support but CUDA kernels cannot transfer to RSP; reuse quantization principles. [official Engram demo](https://github.com/deepseek-ai/Engram) mocks backbone components, so reject it as a production trainer replacement. [MLX-LM batch generation](https://github.com/ml-explore/mlx-lm#python-api) is an available upstream teacher path, subject to current service ownership. No integration executed. **ANALYTIC source-derived:** SC64 snapshot `a1e7996d…`, `fw/rtl/n64/n64_pi.sv:mem_offset` and `memory_arbiter.sv`, provides **64 MiB SDRAM**; larger banks need a separately validated tier, and PI preempts SD work.

## Ranked proposals after L60 — do not edit the queue

GPU-hour estimates are **HYPOTHESIS**, extrapolated from **MEASURED-TRAIN historical 111–124k tokens/s**; actual queue throughput differs. Reuse completed checkpoints, freeze data/decoding, evaluate paired sealed holdouts, and preserve packed numerical parity. Rank by decision reversals per compute, not expected score.

| Rank | Proposed experiment | HYPOTHESIS GPU-hours / information gained |
|---|---|---|
| First | Best base: control, rank-128 head, FFN-INT3 mixed precision; each 50M-token continuation. Factor head from effective tied weight, retaining original embedding. | ~0.34–0.38 h training-only estimate plus eval/QAT overhead. Tests the cheapest major byte/residency gains; matched packed logits expose runtime mismatch. |
| Second | Best resident base: equal 100M-token original-data control, verified synthetic facts, sequence-distilled teacher mixture. | ~0.67–0.75 h training-only estimate plus eval; teacher time separate N/q. Separates inadequate training volume from data/objective bottlenecks. |
| Third | Best resident base: equal 100M-token dense control, narrow Top2 expert bank, token-hashed memory; include route/table shuffle at eval. | ~0.67–0.75 h dense-rate estimate; sparse implementation may cost 1–3×. Tests both deprioritized families; promote promising pilot to longer exposure instead of declaring mature quality. |
