# Falcon-H1-Tiny-90M-Instruct on N64: quantization study (INCOMPLETE)

**Decision:** use W8 g32 GPTQ as the initial quality-first console format, with a tied W8 row embedding/head and an SD-streamed execution plan. This is not a validated real-time or all-SDRAM solution. The mixed plans measured here do not establish W8-equivalent quality at lower bit budgets; do not substitute uniform W4. Results: `/Volumes/NVM/Tensor64-Private/results/falcon-n64-quant/main/`; study driver `experiments/quant_sweep/falcon_n64.py`; results are host CPU numerical emulation, not console measurements. The task prohibits console and GPU use.

## Ranking by KL (measured candidates)

MEASURED-PC: 100 held-out teacher-forced examples, 64 calibration examples; PC agreement is mean positional generated-token agreement and exact count on 30 PC prompts, relative to FP32. FP32 bpb 1.2688. This table is the earlier full-context run: teacher-forced scoring saw the full prompt+answer rather than a 64-token window, and it recorded no held-out generation agreement. The 64-token rerun is in the "ctx64 result" section below. PC generation caps total length at 64. KV/state are FP32 for the rows below; Tick prices FP16 KV instead, so the price is a different precision assumption. SIM-TICK figures are extrapolations, not timings measured on the console; sizes are the modeled matrices including the tied head, not a full packaged image.

| rank | body / head | bpb MEASURED-PC | KL MEASURED-PC | top-1 MEASURED-PC | PC match / exact MEASURED-PC | weight bytes SIM-TICK | ms/token SIM-TICK |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | W16 row / W8 row | 1.2682 | 0.0016 | 0.977 | 0.851 / 21 | 165,281,792 | 9,254 |
| 2 | W8 g32 GPTQ / W8 row | 1.2669 | 0.0020 | 0.977 | 0.757 / 19 | 95,966,336 | 5,693 |
| 3 | W6 g32 GPTQ / W8 row | 1.2644 | 0.0245 | 0.915 | 0.445 / 6 | 77,411,456 | 4,740 |
| 4 | W4 g64 GPTQ + Hadamard / W8 row | 1.2858 | 0.1752 | 0.783 | 0.281 / 1 | 56,537,216 | 3,670 (rotation lower bound) |
| 5 | companded W4 g32 RTN / W8 row | 1.3183 | 0.3940 | 0.690 | 0.243 / 1 | 58,856,576 | 3,787 lower bound; lookup unpriced |
| 6 | W4 g64 GPTQ / W8 row | 1.3187 | 0.5057 | 0.660 | 0.235 / 1 | 56,537,216 | 3,668 |
| 7 | W3 g32 GPTQ / W8 row | 1.5071 | 1.3982 | 0.464 | 0.097 / 0 | 49,579,136 | 3,311 |

### ctx64 result: quality at the real 64-token context (b-5fbif.18)

MEASURED-PC, same 100 held-out items, 64 calibration examples and 30 PC prompts as above. Each scored token sees at most the previous 63 tokens, and each window is recomputed from scratch, so older text cannot leak through the recurrent Mamba state. The reference is FP32 weights with FP16 KV. Held-out generation is greedy from each of the 100 held-out prompts (up to 36 new tokens, total length at most 64), compared position by position with the reference; "exact" counts identical generations. KV is FP16 for every row; Mamba state stays FP32 (not quantized in this run). Results: `/Volumes/NVM/Tensor64-Private/results/falcon-n64-quant/ctx64/summary.ctx64.json`.

| body / head | bpb | KL | top-1 | PC match / exact (of 30) | held-out gen match / exact (of 100) | ms/token SIM-TICK |
|---|---:|---:|---:|---:|---:|---:|
| FP32 reference | 1.2670 | 0 | 1 | 1.000 / 30 | 1.000 / 100 | not priced |
| W8 g32 GPTQ / W8 row | 1.2650 | 0.0020 | 0.976 | 0.777 / 19 | 0.857 / 65 | 5,693 |
| W6 g32 GPTQ / W8 row | 1.2626 | 0.0247 | 0.915 | 0.445 / 6 | 0.493 / 12 | 4,740 |
| 4-bpw allocation (198 W2o g16 + 18 W3 g32 matrices; see b-5fbif.22 below) | 4.2268 | 9.9229 | 0.033 | 0.013 / 0 | 0.008 / 0 | 3,424 (historical model) |

The 64-token window preserves the KL ordering of the three candidates retested here. W8 g32 stays within 0.002 KL of the reference and reproduces 65 of 100 held-out generations exactly. W6 loses most generation agreement despite a slightly lower bpb, so bpb alone does not separate them. The 4-bpw allocation, the feasible non-uniform allocation from the earlier grid, still fails quality at this context. The W8 g32 decision stands.

### Where W8 loses generation agreement: ablation and divergence (b-5fbif.18)

MEASURED-PC on flux, same 100 held-out items, 30 PC prompts and FP32/FP16-KV reference. Each row changes one component; "near-tie" = at the first differing token the reference's top-1 and top-2 log-probs differ by under 0.5 nats (`experiments/quant_sweep/falcon_divergence.py`). Results: `/Volumes/NVM/Tensor64-Private/results/falcon-n64-quant/ablate64/flux/` (summaries, `divergence.ablate.json`).

| variant | KL | top-1 | PC exact (of 30) | held-out exact (of 100) | divergences at near-ties | gap >= 1 nat |
|---|---:|---:|---:|---:|---:|---:|
| FP32 body, FP32 KV instead of FP16 (noise floor) | 0.000004 | 1.000 | 30 | 99 | 1/1 | 0 |
| W16 row body (RTN), FP32 head | 0.00032 | 0.988 | 24 | 81 | 19/19 | 0 |
| FP32 body, W8 row head | 0.00044 | 0.989 | 26 | 76 | 24/24 | 0 |
| W8 g32 GPTQ body, float MAC, FP32 head | 0.00151 | 0.976 | 20 | 67 | 33/33 | 0 |
| W8 g32 GPTQ body, RSP-exact MAC, FP32 head | 0.00154 | 0.976 | 20 | 67 | 33/33 | 0 |
| W8 g32 GPTQ body + W8 row head, RSP-exact (selected) | 0.0020 | 0.976 | 19 | 65 | 35/35 | 0 |

Every divergence in every variant starts at a reference near-tie, and in 32 of 33 (W8 body) the variant picks the reference's second choice. No variant ever overrides a confident reference token. Even a 16-bit body, numerically almost lossless (KL 0.0003), changes 19 of 100 greedy generations, so exact match against the FP32 greedy output measures how many near-ties a model meets in 36 tokens, not quality. RSP-exact arithmetic costs nothing over float MAC (67 vs 67). The losses split roughly into: the W8 head alone 24 items, the W8 body alone 33, both 35 (overlapping near-ties). The FP16-KV choice moves 1 item. Conclusion: W8 g32 loses no confident predictions; the differing outputs are paraphrases at points where the reference itself was undecided. The right quality test from here is a judged comparison (blind pairwise or likelihood of each continuation under the reference), not exact match.

### Reconciled token pricing (context 64, FP16 KV)

Formula: `max(PI, SP DMA, RSP matrix work) + Mamba prep/scan/gate + attention + optional rotation` = SIM-TICK partial estimate. PI uses MEASURED-PHYS 2.4078 ticks/B; SP DMA uses MEASURED-PHYS 365.53 MB/s and 365.53/338.91 contention; RSP is MEASURED-PHYS-anchored / ANALYTIC or assumed by format; Mamba is carried over from the legacy physical INT16/RSP scan and CPU prep/gate (not timing of the W8 FP32 state path); attention is SIM-TICK; rotation is an ANALYTIC lower bound. Full overlap is assumed for matrix resources, not validated. This is not an end-to-end console timing: SD latency for nonresident W8, norms, residual additions, embedding lookup and head selection are unpriced.

| body / tied head | matrix bytes ANALYTIC | PI ms | SP DMA ms | RSP ms | Mamba ms | attention ms | ms/token SIM-TICK |
|---|---:|---:|---:|---:|---:|---:|---:|
| W4 g32 / W8 row | 58,856,576 | 3,023.25 | 173.66 | 777.83 | 332.18 | 431.80 | 3,787.24 |
| W4 g64 / W8 row | 56,537,216 | 2,904.11 | 166.82 | 712.88 | 332.18 | 431.80 | 3,668.10 |
| W8 g32 / W8 row | 95,966,336 | 4,929.45 | 283.16 | 659.54 | 332.18 | 431.80 | 5,693.43 |

`checkpoint_tick.predict` derives its 1,073.27 ms MLP/norm/other from step minus profiled DMA, the single enclosing Mamba+attention counter, and head elapsed; it is a mixed residual, not an isolated norm counter. The 841.89 ms head is the physical `SMOL_STEP_SPLIT` interval around `sd_head_greedy` (`benchmarks/n64/falcon_decoder.c`): it includes RMS norm, weight GEMV and greedy selection, not merely selection. DMA counters are nested in the step/head, so these aggregates cannot be added to a new matrix ledger. Both are excluded in full because their non-matrix pieces cannot be isolated; this may understate latency. Matrix bytes, scales and row bases, including the tied head once, are priced by `tick_falcon.py` instead. Source calibration: `checkpoint_tick.FALCON_PHYSICAL` stage-8 n20; SP calibration `quant_decode_cost.py` b-5fbif.12. Grid regenerated with `falcon_report.tick_grid()`; format-specific RSP rates outside the W4 g64 anchor are extrapolations/assumptions.

Source audit: the legacy `SMOL_STEP.attn_ticks` encloses **both** fine Mamba and fine attention. Treating the leftover as attention without removing fine Mamba counted ~332.18 ms twice per Falcon token. The corrected all-W4 g32 plan in this study is 3,410.20 ms; the table prices the W8 row head instead. The distinct event-sim all-W4 estimate (~3,393 ms) uses different row metadata. These are model comparisons, not physical token measurements; no numerical results or format choices changed.

Rank is KL only, not a composite optimization; the complete candidate table is generated by `falcon_report.py` from the private results. The mixed plans below were evaluated separately. W8 g32 is the **quality-first console recommendation**, not a proven resident recommendation: its modeled weights exceed 64 MiB SC64 SDRAM, and SD streaming is not priced by the resident PI-floor model. W4 has materially poorer agreement and is not recommended as a uniform console format. Any resident mixed format must be measured before claiming it recovers W8 quality. Allocator budgets count the tied head; with the currently tested W2 g16 body and W8 row head, minimum modeled matrix weight storage is 3.9509 bpw, so the 3-bpw target is infeasible within that grid. Additional tokenizer, non-matrix parameters, state, buffers, and alignment reduce actual free space further.

### b-5fbif.22: state/KV precision at ctx64, and why alloc_b4 failed

MEASURED-PC, same 100 held-out items, 64 calibration items and 30 PC prompts as the W8 row, W8 g32 GPTQ / W8 row head, RSP-exact MAC, Q15 activations. `ssm=s16/s8` stores the Mamba recurrent state, conv state and dt (post-softplus) at that width with one scale per vector, and decodes token by token with a cache (scoring and generation), so the quantized state is actually carried; the earlier `ssm=` option never fired in scoring because teacher-forced windows used `use_cache=False` (path check: fp32 body through the stepped path KL 1.6e-8, ssm=s16 on fp32 body KL 1e-7). Results in `ctx64/summary.ctx64.json`.

| row | KL | top-1 | PC exact /30 | held-out gen match / exact /100 | ms/token SIM-TICK |
|---|---:|---:|---:|---:|---:|
| W8 (state fp32, KV fp16) | 0.00197 | 0.9763 | 19 | 0.857 / 65 | 5,693 |
| W8 + state/conv/dt s16 | 0.00196 | 0.9767 | 19 | 0.855 / 64 | 5,693 |
| W8 + state/conv/dt s8 | 0.00463 | 0.9563 | 18 | 0.786 / 46 | 5,693 |
| W8 + KV int8_h64 (state fp32) | 0.00694 | 0.9489 | 16 | 0.654 / 34 | 5,593 |

s16 state is free (KL within 1e-5, 64 vs 65 exact). s8 state and int8 KV each cost more than the whole W8 weight quantization; keep state s16 and KV fp16.

alloc_b4 (3.98 bpw, KL 9.9) was not a format bug. Pack/unpack and scales are fine: RSP-exact GEMV matches the dequantized float matmul to 1e-4 for W8/W4/W3/W2o and reconstruction error rises W8 < W4 < W3 < W2o (`test_falcon_alloc.py`). Plan dispatch is fine: the plan really was 198 W2o g16 + 18 W3 g32 matrices. The 4 bpw total includes the W8 tied head, which leaves the body about 3 bpw, so the only feasible corner is W2o (uniform W2o: 3.95 bpw, KL 10.66; alloc_b4 beats it at 9.92-9.97). Uniform W3 (KL 1.40) costs 4.36 bpw, so it was never a like-for-like comparison. The broken piece is the per-block KL additivity assumption: summing per-block dKL gave 4.05 for a plan that measured 9.97 (uniform sums vs measured: W4 0.39 vs 0.51, W3 1.01 vs 1.40, W2o 4.82 vs 10.66), and the 9 per-type sums for the same W2o plan give 7.67, not 4.82. Sensitivity signs are all positive. `falcon_report.allocate` now maps the additive sum through the measured uniform points (`predicted_kl`, within ~15 percent for alloc_b4 and uniform W4) and reports `feasible` against KL 0.0025. The unit test fails on the old allocator (`predicted_kl` missing) and passes on the new one.

**5.9 bpw W8/W6/W4 mix search (b-5fbif.22 step 3): ruled out.** 5.9 bpw total (W8 head included) is 64.0 MiB, so a W8 body cannot stay: uniform W6 g32 is 73.8 MiB and uniform W4 g64 53.9 MiB. W6 and W4 sensitivities against the W8 base were measured per block and per matrix type at ctx64 (16 items, `ctx64/sens.*.json`; W6 sums to +0.018 over 24 blocks, W4 +0.390; out_proj +0.0098/+0.195 and down_proj +0.0038/+0.101 dominate). Exact knapsack over bytes (`falcon_mix_search.py`, block / type / matrix units) at 5.9 bpw, then full ctx64 evaluation of the two best plans (accept bar KL <= 0.0025, top-1 >= 97%, exact >= 60/100):

| plan (formats, matrices) | bpw / bytes | predicted KL (calibrated) | KL | top-1 | PC exact /30 | held-out gen match / exact /100 |
|---|---|---:|---:|---:|---:|---:|
| W8 g32 reference | 8.44 / 95,966,336 | - | 0.0020 | 0.976 | 19 | 0.857 / 65 |
| matrix-level: 122 W6, 90 W4, 4 W8 | 5.90 / 67,107,072 | 0.067 | 0.0731 | 0.847 | 3 | 0.337 / 1 |
| type-level: 72 W6, 96 W4, 48 W8 | 5.82 / 66,171,008 | 0.093 | 0.0911 | 0.836 | 2 | 0.311 / 1 |

Both miss every bar by more than 29x on KL, 12 points on top-1 and 59 on exact. Even the cheapest single W4 matrix type (+0.005 KL) is twice the whole allowance (+0.0005 over the W8 base), and fitting 64 MiB needs about half the body at W4. No W8/W6/W4 mix near 5.9 bpw reaches W8 quality; W8 stays the format and SD streaming stays the path. (Calibrated prediction vs measured: 0.067 vs 0.073, 0.093 vs 0.091.)

## Sensitivity and allocations

MEASURED-PC, 16 teacher-forced items, one change relative to W8 g32: W4 g64 in all Mamba `out_proj` matrices added KL 0.1937, down projections 0.0984, up projections 0.0358, and in projections 0.0292. Layer 5 was most sensitive among whole-layer W4 swaps (+0.0615); first layer +0.0339 and last +0.0186. Matrix-type changes cover all layers, not one matrix at a time; cross-effects and allocator additivity remain unvalidated.

MEASURED-PC / SIM-TICK: the 4-bpw allocation achieved 3.9849 modeled total matrix bpw (45,326,976 bytes), bpb 4.2339, KL 9.9737, top-1 0.034, PC positional agreement 0.009 and 0/30 exact; its FP16-KV Tick price was 3,424 ms/token in the earlier model (not repriced here). The 5-bpw allocation selected W4 throughout the body and exactly reproduced the W4 row above; it is **not** an acceptable replacement for W8. The nominal 3-bpw allocation was infeasible and actually used 3.9509 bpw. Modeled residency is only a matrix-byte fit, not a complete cartridge image.

Hadamard timing was repriced after completion using `tick_falcon.py` at commit 8af178d62: 2.14 ms added for activation rotations, still an analytical lower bound excluding shuffles, normalization and memory traffic. Quality was not rerun because the timing model change does not change inference.

## Root cause of int8 failure

The prior fake-quant scale calculation clamped to `1e-12` before casting to FP16. Extremely small Mamba `in_proj` rows then acquired a zero FP16 scale, yielding NaNs from division by zero and ultimately `<|pad|>` output. Flooring the scale to `2^-14` before FP16 conversion prevents that failure; see [the quant sweep analysis](2026-11-17_quant_sweep_monad_falcon.md#root-cause-of-the-falcon-int8_pc--int4_g64-nan) and `tests/test_quant_sweep_scale_floor.py`. The Mamba state parameters being FP32 was not the cause.

## Kernel sketch and remaining validation

Candidate W8 g32 body and W8 row head: DMA separately aligned packed signed-byte weights and group or row scales; LPV places signed bytes in vector lanes, multiply with quantized activation lanes, accumulate in the RSP 48-bit accumulator, recover the selected accumulator slices and apply scales. Exact shift, saturation, rounding, scale representation, tiling, and DMA schedule must match the numerical contract in `rsp_numerics.py` and be verified on real hardware. This is a sketch, not a measured implementation. A mixed W4/W8 kernel additionally needs separately aligned scale arrays and nibble unpack, format dispatch, and outlier handling.

Open: extend and validate single-matrix W2/W3/W4 sensitivity and mixed allocations; test lower-precision Mamba state and KV alternatives against the ctx64 baseline; account for all image bytes and SD streaming; measure full Hadamard rotation overhead; compare actual console RSP operations and timing only after authorized console validation. Companded lookup and all non-anchored kernel prices are unvalidated extrapolations. Nonlinearities and portions of recurrent state in this emulator are not a complete RSP execution model.

## Sub-8-bit QAT result (b-5fbif.23, closed negative)

MEASURED-PC, flux 3090, ctx64 study set (100 items, 2700 tokens; PC exact of 30 study prompts), 3000-step self-distill QAT from the FP32 model (`experiments/quant_sweep/falcon_qat.py`, results `~/t64/results/qat` on flux):

| variant | KL vs FP32 | top-1 | PC exact /30 | gen match | divergent items /100 |
|---|---:|---:|---:|---:|---:|
| W16 row (control) | 0.00056 | 0.987 | 24 | 0.911 | 25 |
| W8 g32 (selected) | 0.00194 | 0.976 | 19 | 0.851 | 37 |
| W6 g32 GPTQ | 0.0247 | 0.915 | 6 | 0.491 | 88 |
| W6 g32 QAT | 0.0163 | 0.929 | 9 | 0.564 | 80 |
| mixed plan F (~5.9 bpw) QAT | 0.0697 | 0.864 | 3 | 0.396 | 97 |
| mixed plan B QAT | 0.0959 | 0.853 | 1 | 0.334 | — |
| W4 g32 QAT | 0.2196 | 0.776 | 1 | 0.282 | 100 |

Mean FP32 log-prob of each format's own greedy continuation, versus FP32's -0.5044 nat/token: W16 -0.0064, W8 -0.0051, W6 GPTQ -0.0318, W6 QAT -0.0101, mixed plan F QAT -0.0512, W4 QAT -0.1843. Held-out exact continuations of 100: W16 75, W8 63, W6 QAT 20, W4 QAT 0. Unlike W8, W6 and below produce divergences at reference gaps of 1 nat or more. Full table and paths: lane result t64-falcon-qat (commits 5c3e6f3ed, 25a6fde41, 4f548153a).

QAT cuts W6 KL by a third but leaves it about 8x W8, and no mixed allocation reaches the W16-to-W8 band. W8 g32 stays. The console speed path is SD staging and prefetch (`2026-11-19_falcon_sd_staging_design.md`). Once SD reads hide under the roughly 9.9 s compute window, fewer bytes stop paying until compute shrinks. Resume this only if SD time is exposed again after prefetch.

### Expert quantizations vs a fully resident N64 budget, and N64-native sub-scale formats (b-5fbif.27, 2026-11-19)

MEASURED-PC unless marked SIM-TICK. Owner question: of the expert-made quantizations of this model, which fit in cart SDRAM + RDRAM with good quality, and can we emulate similar precision with N64-friendly formats? Full table, every row tagged: `/Volumes/NVM/Tensor64-Private/results/falcon-n64-quant/expert-quants-20261119/RESULT_TABLE.md`.

**Residency budget (MEASURED, RUN.md + async7 guest log).** Image 58,654,720 B, resident at boot 52,051,968 B, so 6,602,752 B is code/state/scaffolding. If SD streaming is dropped entirely: SDRAM below the 1 MiB USB window 52,117,504 B (0x3800000) + the 7 MiB above it filled once at boot by SD_READ 7,340,032 B + the RDRAM streaming buffers freed 488,448 B = **59,945,984 B = 59.95 MB (57.17 MiB)**. Minus 537,344 B of F32 non-matrix tensors = **59,408,640 B = 5.223 bpw** over 90,996,736 linear parameters (all-parameter bpw including aux 5.239). Any candidate above 59,408,640 linear bytes needs the stream.

**Survey.** `tiiuae/Falcon-H1-Tiny-90M-Instruct-GGUF` @ 578d134817c1 ships K-quants Q2_K..Q8_0, i-quants IQ2_M..IQ4_NL (no importance matrix) and TQ1_0/TQ2_0; `mradermacher/...-GGUF` @ fa186ca32c2c has the same static K-quants at the same sizes; `mlx-community/...-4bit` @ 12db8d70c659 has MLX 4/5/6/8-bit (4-bit 51.5 MB, 5-bit 62.9 MB); `onnx-community` q4 is 134 MB. The published `IQ2_M` and `IQ3_XXS` files carry no GGUF magic and are corrupt. No AWQ/GPTQ/EXL2/HQQ of this model exists. Our own imatrix quants (`llama-quantize`, build 12359, imatrix from a generic calibration text outside every eval set) fill the gaps: 8 recipes plus per-tensor-class variants.

llama.cpp KL is `llama-perplexity --kl-divergence-base` against the BF16 GGUF on one pinned 150-chunk c512 text (wikitext-2 test second half), Mac Pro; study KL is `experiments/quant_sweep/falcon_n64.py` at ctx64, 100 held-out items and 30 PC prompts vs FP32, same harness as the W8 anchor. The columns use different references and text, so they are only comparable within themselves.

| candidate | linear bytes | bpw | fits 5.223 | llama KL | study KL | top-1 | PC exact /30 | gen exact /100 |
|---|---:|---:|:--:|---:|---:|---:|---:|---:|
| FP32 reference | — | 1.267 (bpb) | — | — | 0 | 1.000 | 30 | 100 |
| BF16 control (dequant-path check) | 181,993,472 | 16.000 | n/a (control) | — | 0.0000 | 0.995 | 30 | 93 |
| own-r1 (Q5_K ssm_in/attn_q/o, Q6_K ssm_out/k/v, Q4_K rest) | 58,595,328 | 5.151 | yes | 0.769 | 0.1517 | 0.788 | 3 | 0 |
| own-r3 (Q6_K ssm_out, Q5_K ffn_down, Q6_K k/v) | 55,609,344 | 4.889 | yes | 0.910 | 0.1797 | 0.770 | 2 | 1 |
| own-Q5KS_im_emb4_ffn4 | 56,924,160 | 5.005 | yes | 0.901 | 0.1764 | 0.776 | 3 | 1 |
| own-r4 (r1 + Q3_K embd) | 55,162,880 | 4.850 | yes | 1.707 | 0.3356 | 0.704 | 3 | 0 |
| Q4_K_M (tiiuae) | 56,930,304 | 5.005 | yes | 1.458 | 0.3229 | 0.714 | 1 | 1 |
| own-Q4KM_im | 56,930,304 | 5.005 | yes | 1.113 | 0.2327 | 0.761 | 2 | 1 |
| IQ4_XS / IQ4_NL / Q4_K_S / Q4_0 | 53,621,760 / 55,511,040 B | 4.71–4.88 | yes | 1.47 / 1.62 / 1.50 / 2.21 | 0.329 / 0.334 / 0.346 / 0.555 | 0.73 / 0.73 / 0.71 / 0.63 | 3 / 3 / 1 / 0 | 0 |
| Q5_K_M (tiiuae) | 65,519,616 | 5.760 | **no** | 0.548 | 0.0883 | 0.843 | 2 | 5 |
| Q6_K (tiiuae) | 74,645,760 | 6.562 | **no** | 0.193 | 0.0291 | 0.903 | 8 | 6 |
| Q8_0 (tiiuae) | 96,684,032 | 8.500 | **no** | 0.029 | 0.0025 | 0.971 | 21 | 47 |
| W8 g32 + W8 row head (anchor) | 95,966,336 | 8.437 | **no** | — | 0.0020 | 0.976 | 19 | 65 |

Bytes are GGUF tensor bytes minus the 537,344 B F32 aux; files are 1.1–1.4 MB larger. The BF16 control reproduces the HF weights (KL 0.0000, 30/30 PC exact), so the dequant path (`llama-quantize --allow-requantize` -> F32 GGUF -> study loader, `token_embd` divided by the embedding multiplier 0.11083984375) is exact for BF16/F16/Q8_0/K-quants; i-quant types use llama.cpp's own dequant, not reimplemented.

**N64-native formats.** K-quant-like superblock: 4/5/6-bit symmetric codes, one fp16 row base and a 6-bit integer sub-scale per group of 32 (`w4s_g32`, `w5s_g32` = nibble plus one high bit-plane, `w6s_g32`) in `rsp_numerics.py`. The RSP unpacks nibbles with LPV/LUV, re-inserts the 5th bit with 16x shift plus OR per lane, multiplies against Q15 activation lanes and accumulates in the 48-bit accumulator; the sub-scale is applied with the row base in the CPU epilogue, so no per-group fp16 vector multiply. Same sets and harness as W8.

| format | weight bytes | bpw | fits | study KL | top-1 | PC exact /30 | gen exact /100 | ms/token SIM-TICK |
|---|---:|---:|:--:|---:|---:|---:|---:|---:|
| W8 g32 + W8 row head | 95,966,336 | 8.437 | no | 0.0020 | 0.976 | 19 | 65 | 5,693.43 |
| W5s g32 uniform incl. tied head | 59,336,576 | 5.217 | yes | 0.1188 | 0.828 | 0 | 2 | 3,811.89 |
| N2 mix (gate W4s, o/k/v W6s, rest W5s) | 59,336,576 | 5.217 | yes | 0.1290 | 0.814 | 1 | 1 | 3,811.89 |
| W4s g32 uniform incl. tied head | 47,961,984 | 4.217 | yes | 0.4417 | 0.667 | 2 | 0 | 3,227.62 |
| W6s g32 uniform | ~70,523,977 | 6.200 | no | not run (W6 g32 GPTQ 0.0247) | — | — | — | 4,740 (W6 anchor) |

The N2 mix is byte-neutral against uniform W5s (gate savings equal the o/k/v additions), so it buys nothing and costs KL. W5s beats the best fitting expert quant (own-r1, KL 0.1517) at the same bytes: the fp16 row-base x 6-bit sub-scale tracks this model's per-row dynamic range better than Q4_K's nested fp16 scales.

**Verdict.** Nothing at or below 5.22 bpw keeps W8 quality: the best fitting expert quant is own-r1 at study KL 0.1517 (llama KL 0.769), 75x the W8 KL, and the only better expert quant, Q5_K_M, needs 6.1 MB more than the cart has. The model is uniformly sensitive, so per-tensor mixing cannot recover the body's loss. Keep **W8 g32 + SD streaming** as the console format. If full residency is required, the next console slice to try is **W5s_g32 uniform incl. the tied head: 59,336,576 B, 5.217 bpw, KL 0.119, SIM-TICK 3.81 s/token** - a fully resident but clearly lower-quality configuration; the W8 anchor stays for quality and the residency win does not pay while SD reads hide under the ~9.9 s compute window.
