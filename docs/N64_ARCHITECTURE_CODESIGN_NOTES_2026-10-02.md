# N64 model/architecture co-design notes (living document)

Started 2026-10-02. Purpose: record which properties of a language model are cheap or
expensive on the N64, so they can drive (a) the choice of a different released
checkpoint and (b) a possible future custom-trained model. Entries are labeled
**measured** (Ares guest counters, cloud re-quantized SmolLM2-135M-Instruct g64 pack),
**derived** (arithmetic from measured/known sizes), or **hypothesis** (not yet tested).
Ares guest counters are not host time and not physical-console time; PI/RSP timing in
Ares may not match real hardware or EverDrive/SummerCart64 behavior.

## 1. Measured baseline (SmolLM2-135M-Instruct, g64 INT4, first end-to-end decoder)

Guest seconds at 46.875 MHz, "What is gravity?" prompt (34 tokens), cloud Ares run:

| Item | Value |
|---|---|
| Prefill, 34 tokens, layer-major batched | ~161 s (~4.7 s/token of prompt) |
| Decode step | ~33.6 s/token |
| of which ROM->RDRAM streaming (75.6 MB/token) | 14.6 s (~5.2 MB/s) |
| of which RSP GEMV (scalar nibble unpack kernel) | 16.5 s |
| of which CPU FP32 epilogue (scale/bias per group) | 1.8 s |
| of which attention at ctx~35 | 0.4 s |
| of which quantize / norm / activation | 0.3 s |
| Vocabulary head share (tied embedding GEMV) | 6.9 s (21%) |
| RDRAM use | ~5.8 MiB of 8 MiB (KV cache 3.7 MB at ctx 160 is the largest item) |

Target is ~10 s/token. The first optimization pass should reduce RSP time (kernel is
dominated by per-element scalar `mtc2` unpacking) and overlap PI streaming with
RSP/CPU work. After that, streaming bytes per token is the hard floor.

## 2. Hardware constraints that matter for model design

- **RDRAM is 8 MiB (with Expansion Pak); weights do not fit.** A 135M-parameter model
  at ~4.5 bits is 76 MB, so every decoded token re-reads essentially all weights from
  cartridge ROM over the PI bus. Decode is bandwidth-bound by construction.
- **PI streaming rate is the ceiling.** Measured ~5.2 MB/s in Ares (to be checked
  against raw DMA vs `dfs_read`). Tokens/s <= PI MB/s divided by streamed MB/token.
  At 5 MB/s, 10 s/token allows ~50 MB streamed/token; 1 s/token needs ~5 MB.
- **Compute is cheap by comparison.** RSP: 8 x 16-bit lanes, one multiply-accumulate
  vector instruction per cycle at 62.5 MHz (~0.5 G MAC/s peak). Derived: 135M
  weight-MACs/token is ~0.3 s of pure MAC issue; even with 2-3x unpack overhead the
  RSP should reach about 1 s/token, so streaming, not math, becomes the limit.
- **RSP has no FP, no int8/int4 dot product, no exp.** It has vrcp/vrsq (good for
  RMSNorm), 48-bit accumulators, and shift-by-multiply tricks. Nibble unpack costs
  extra vector ops. Softmax/SiLU/RoPE run on the VR4300 FPU (single precision).
- **DMEM is 4 KB.** Tiles must be small; every matrix is streamed through it.
- **Scalar CPU ~93.75 MHz, 16 KB D-cache.** Per-element FP work (epilogue, attention
  softmax) is the second tier of cost.

## 3. Feature scorecard for the current model (SmolLM2-135M)

| Property | Value | Cost on N64 | Notes |
|---|---|---|---|
| Parameter count / streamed bytes | 134.5M / 75.6 MB per token | **Dominant** | Directly sets tokens/s via PI bandwidth. |
| Tied vocab head | 49152 x 576 = 28.3M (21% of params) | **High** | 15.9 MB streamed every token only to take an argmax. Tied embedding saves ROM size but not bandwidth. |
| FFN (SwiGLU, 3 matrices) | 75% of per-layer params | **High** | 576->1536 gate, up, down. Gated FFN is 3 matrices where a plain MLP is 2. |
| Depth 30, width 576 | 210 projections/token | Medium | Narrow matrices have low arithmetic intensity and many tiny RSP commands / DMA setups; per-op overhead matters. |
| GQA 9q/3kv, head_dim 64 | KV 23 KB/token position | Medium | KV for ctx 160 = 3.7 MB of 8 MiB RDRAM. Sets a context ceiling. |
| Softmax attention | O(ctx) per layer per token | Low now, grows | 0.4 s at ctx 35; scales linearly with context and runs in FPU. |
| RMSNorm | 2/layer + final | Low | vrsq-friendly; currently CPU, negligible. |
| RoPE | per q/k head | Low | Precomputed sin/cos tables. |
| SiLU gating | exp per FFN element | Low-Medium | 1536 exp/layer/token on FPU; could use table/polynomial. |
| Group-affine INT4 (g64) | scale+bias per 64 weights | Medium | Per-group dots need an FP epilogue (1.8 s/token measured). Metadata is 6% of bytes. |
| bf16 KV cache | 2 B/element | Medium | RDRAM capacity limiter; int8 KV is a candidate. |

## 4. Design directions (hypotheses)

1. **Reduce streamed bytes per token, not FLOPs.** Anything that reuses weights already
   resident in RDRAM is nearly free by comparison:
   - **Weight-tied / looped depth (recurrent depth):** one ~2-4 MB block kept resident
     in RDRAM and applied N times. Derived: a 4M-parameter block looped 16x is ~64M MACs
     (~0.15-0.5 s of RSP time) and ~0 PI traffic per extra loop. This is the best match
     found so far between model structure and N64 resources.
   - **Speculative / parallel decoding:** a small resident draft model plus one
     batched verification pass streams the big model once for k tokens. Prefill already
     shows batching amortizes streaming (~4.7 s/token for a 34-token batch vs 33.6 s
     for one token).
   - **Mixture-of-experts with very few active parameters:** ROM is random-access, so
     only the selected experts' bytes stream. Needs small experts (hundreds of KB) to
     keep PI reads efficient.
   - **Early exit / layer skipping**, with caveats on quality for tiny models.
2. **Shrink or restructure the vocabulary head.** 8K-16K vocabularies cut the head 3-6x.
   Alternatives: clustered/hierarchical softmax, or a resident shortlist (n-gram table
   or top-K candidates) with exact rescoring of only those rows (K x 288 B reads).
3. **Hardware-friendly quantization.** Per-output-channel scales apply once per row
   instead of per group (no per-group epilogue); the earlier rowwise INT4 experiment was
   16% relative RMSE with post-training quantization, so quantization-aware training
   would be needed. Lower bit widths (3-bit, 2-bit, ternary) cut bytes directly;
   lane-aligned packing (rows in lanes, 4 nibbles per 16-bit lane) makes unpacking
   cheap on the RSP.
4. **Constant-state sequence mixers (SSM/RWKV/conv hybrids)** remove the KV cache and the
   O(ctx) attention cost, which helps RDRAM budget and long context. They do not by
   themselves reduce streamed weight bytes, so total parameters still decide speed.
   LFM2.5-230M (conv + GQA) has 1.7x the parameters of SmolLM2-135M, so expect about
   1.7x the streaming time unless its conv layers are much cheaper per byte.
5. **Layer-major batching is natural** for prefill; any scheme that decodes several
   positions per weight pass (multi-token prediction heads, lookahead) benefits.

## 5. Questions to resolve with experiments

- Is Ares PI throughput limited by `dfs_read` overhead or by the modeled bus timing?
  (Raw `dma_read_async` microbenchmark; compare with ROM header PI timing fields.)
- What does a nibble-unpacked vector kernel cost per weight in Ares guest time?
- How much of the decode step can be overlapped (PI vs RSP vs CPU epilogue)?
- Real-hardware PI rates with EverDrive X7 / SC64 (not measurable in Ares).
- Quality/size tradeoffs of 3-bit and per-channel quantization for sub-200M models.
- Memory cost of KV at longer context (int8 KV, sliding window).

## 6. Candidate checkpoints (configs read from Hugging Face; bytes are derived at ~4.5 bit/weight)

| Candidate | Params | Layers x width | Vocab (head share) | Sequence mixer | Streamed MB/token | Guest s/token at 5.2 MB/s |
|---|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | 134.5M | 30 x 576 | 49152 (21%) | GQA attention | 75.6 (measured) | 14.6 (measured) |
| Falcon-H1-Tiny-90M-Instruct | ~90M | 24 x 512 | 32768 (~19%) | parallel Mamba2 + GQA per layer | ~50 | ~9.7 |
| LFM2.5-230M | ~230M | 14 x 1024 | 65536 (~29%) | short conv + GQA | ~130 | ~25 |
| Qwen3.5-0.8B | ~0.8B | 24 x 1024 | 248320 (~32%, 254M) | 18 Gated DeltaNet + 6 full attention | ~450 | ~87 |

Reading: at a fixed PI rate, speed tracks parameter count, so architecture matters mostly
through (1) the vocabulary-head share, (2) constant-size recurrent state vs a growing KV
cache, and (3) the cost of the non-matmul ops (scan, conv, softmax). Qwen3.5-0.8B has the
most interesting mixer (3:1 linear/full attention) but its 254M-parameter tied head alone
exceeds the whole SmolLM2 model. Falcon-H1-Tiny-90M is the best fit among released
instruct checkpoints; its quality at 90M is unverified. MobileLLM-R1-140M and
Gemma-3-270M-it are gated and were not checked (Gemma's 262k vocabulary would dominate).
Looped/weight-shared models found so far are BabyLM-scale research checkpoints, not
instruction-tuned.

## 7. Falcon-H1-Tiny-90M optimization plan (derived, pre-baseline; to be replaced by measurements)

Premise: decode is PI-bound (~52 MB/token => ~10 s at 5.2 MB/s) while RSP+CPU are ~1/3 busy,
so **spend spare compute to buy bytes**; do not make compute cheaper.

Ranked candidates (behavior-neutral first):
1. **Batched exact verification (speculative decode).** Layer-major P-position passes already stream each
   slab once for P tokens. A free draft (prompt/self n-gram lookup) verified greedily keeps output identical.
   Marginal cost per extra position is RSP+CPU (~2-3 s), PI cost ~0, so P~3 balances PI vs compute.
   Needs Mamba state rollback: shadow-copy per-layer state before the block (2.4 MB; check RDRAM budget).
   Gain is data-dependent (acceptance rate); measure.
2. **Pin weights in spare RDRAM** (never re-streamed). Every pinned MB saves ~0.19 s/token. Frees room by
   int8 KV (KV ~2 MB at ctx 160 -> ~1 MB) and tight buffers; expect 2-3 MB pinned (~4-6%). Behavior-neutral.
3. **Multi-activation RSP GEMV for prefill.** Prefill re-runs the RSP kernel per position (RSP re-reads and
   re-unpacks each slab; only PI is amortized). Unpack once, accumulate for several activation vectors
   (single 48-bit accumulator => separate MAC passes over unpacked rows staged in DMEM). Prefill-only win.
4. **Lossless code compression: not worth it.** Measured nibble entropy of the g64 INT4 codes is 3.65 bits
   (vs 4): at most ~8% of code bytes, needs variable-length decode (no gather, scalar-only on RSP). Skip.
5. Needs user approval (changes behavior): vocab-head reduction/shortlist (head = 16.8M weights, ~19% of
   bytes; embed table is also the lookup so tied), g128 groups (-5% bytes), mixed 3-bit tensors
   (out_proj has lower code entropy 3.40, a better 3-bit candidate), PI timing (unvalidated).
6. Not promising: Mamba scan on RSP (CPU cost ~0.1-0.2 s est., hidden under PI); VQ/codebook weights
   (needs training); RDP/VI/AI units (no use for this workload).

### 7a. Status / approval log
- Implemented (user-approved): **int8 KV cache** (per position, per kv-head symmetric scale). KV at ctx 160
  1.97 MB -> ~1.04 MB (0.98 MB codes + 61 KB scales); attention also drops bf16 conversion. Native sanity:
  same greedy text as before for the gravity prompt (24 tokens). Ares cost/benefit still to be measured.
- Implemented: optional pinning of vocab-head slabs in RDRAM (`FALCON_PIN_SLABS`), sized from the measured
  INIT heap_used once the ROM runs. Behavior-neutral.
- **Parked, awaiting user approval (behavior-changing):** vocab-head shortlist/reduction, g128 groups,
  mixed 3-bit tensors (out_proj entropy 3.40 bits/code is the best candidate), PI timing. Keep documenting
  ideas here; do not implement.

## 8. Falcon-H1-Tiny-90M measurements (Ares guest, 1-token prompt, default PI timing)

| Step | guest s/token | notes |
|---|---|---|
| Baseline (bf16 KV, double-buffered prefetch) | 10.14 | 51.2 MB/token; PI-bound; RSP 1.07, epilogue 1.16, attn+Mamba 0.96, DMA wait 6.6 |
| + int8 KV | (RDRAM only) | frees ~0.9 MB |
| + pin 5 head slabs (1.47 MB resident) | 9.87 | 49.8 MB/token; same tokens |
| + PI-interrupt-chained ring streamer | **9.51** | PI completion IRQ issues the next slab into a byte ring; 5.23 MB/s sustained |

- Raw PI rate (back-to-back DMAs, idle CPU/RSP) is 5.19 MB/s at any DMA size 16 KB-480 KB: PI cost is pure
  bytes x 0.193 s/MB; DMA size and slab shape do not matter. With the ring, decode is at the bus ceiling.
- RDRAM: heap_used 7.98 MB of 8 MiB after pinning (0.4 MB spare).
- The PI allows one DMA at a time, so "prefetch depth" is only useful if the next DMA is issued by the
  completion interrupt (CPU latency otherwise idles the bus ~3%).
- Behavior-neutral decode is now at the byte floor: further decode speedups need fewer bytes. Candidates needing
  approval: vocab head (18%), g128 (-5%), 3-bit out_proj/other tensors, 8-bit group scale/bias (metadata is
  11% of bytes), contextual FFN group skipping (gate first, then read only the up/down groups with energy;
  ROM is random access), PI timing.
- CPU work (3.5 s/token) is hidden under PI during decode but dominates prefill. Mamba state update is ~1.2 M
  elements/token at ~75 cycles each (VR4300 FP is slow): an RSP fixed-point scan (lanes over the 64-wide
  state, per-row scale from a recurrence bound) is estimated ~100x cheaper. Needs output-level coherence check.
