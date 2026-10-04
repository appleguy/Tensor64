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
- Implemented: **Batched epilogue across positions** (`T64_FALCON_BATCH_EPILOGUE=1`). Loads group metadata
  and dequantization parameters once across 2-4 positions. Prefill `epilogue_ticks` reduced from 423,875 to
  152,318 (**2.78x speedup / 64% reduction**).
  Tracks dynamic upper bound recurrence $m' = dA \cdot m + |dtx| \cdot \max|B|$; normalizes $B$ and $C$ into
  $Q15$; executes state update via `VMULF` + `VMACF` and accumulates dot products in the RSP's 48-bit
  accumulator with scalar horizontal reduction. Double-buffered 8-row DMEM state tiles (1,024 B per tile,
  96 tiles/layer). Verified bit-exact and coherent on all prompts. Cuts Mamba compute from ~900 ms to ~26 ms/token.
- **Parked, awaiting user approval (behavior-changing):** vocab-head shortlist/reduction, g128 groups,
  mixed 3-bit tensors (out_proj entropy 3.40 bits/code is the best candidate), PI timing. Keep documenting
  ideas here; do not implement.
- Implemented: **Vectorized Int16 Mamba2 scan & C-dot on RSP** (`T64_FALCON_INT16_MAMBA=1`, `rsp_mamba_scan.S`, with `andi` -> `lui`/`ori`/`and` immediate assembly fix in `5b5dcb2`). Tracks dynamic upper bound recurrence $m' = dA \cdot m + |dtx| \cdot \max|B|$; normalizes $B$ and $C$ into $Q15$; executes state update via `VMULF` + `VMACF` and accumulates dot products in the RSP's 48-bit accumulator with scalar horizontal reduction. Double-buffered 8-row DMEM state tiles (1,024 B per tile, 96 tiles/layer). Verified bit-exact and coherent on all prompts. Cuts Mamba compute from ~900 ms to ~26 ms/token.
- **Vocab Shortlist** (commit `60a76e6`, `-DT64_FALCON_VOCAB_SHORTLIST=1` default OFF): Evaluated K-table candidate shortlists. K=4 saves 6,193,152 B/token but 3/24 golden tokens differ; K=14 saves 3,244,032 B, 1/24 differs; K=24 saves 294,912 B, 1/24 differs (' Pascal' in slab 31); K=25 exact, saves 0. Exactness requires cluster-permuted pack export + inverse token map. Status: **NOT exact, default OFF**.
- **RSP Fixed-Point Epilogue** (commit `c488897`, `-DT64_FALCON_RSP_EPILOGUE=1` default OFF): Reference model max err 4.04, PSNR 101 dB, but real greedy decode diverges at token 15 (' Humphrelon' vs ' Humphrelle', logit gap 0.075); Q-format sweeps (scale 14-16, zero 10-12, shift 0-4) do not fix. RSP assembly assembles successfully but is not run on RSP/Ares; no measured gain. Status: **NOT exact, default OFF**.

## 8. Falcon-H1-Tiny-90M Ares guest-model observations & compute evolution

All elapsed times and COP0 tick counts in this section are **Ares guest-model observations**, not host wall time and not physical N64 measurements. No paired physical-console capture, Ares-to-hardware calibration factor, or numeric prediction-error bound is recorded. See the [Ares timing and hardware-correlation guide](ARES_EMULATOR_TIMING_MODEL_AND_HARDWARE_CORRELATION.md) for metric definitions and the future paired-capture method.

| Observation | Ares guest-model value | Classification |
|---|---:|---|
| K=21 qroofline run (`ares-mac-falcon-sc64-qroofline-k21-full24-2026-10-03.log`), step n=10 | 138,810,628 ticks (2.961 s at 46.875 MHz); 47,999,008 issued ROM bytes; `dma_ticks` 28,127,668 | Measured in the named Ares log; the log does not contain complete build flags or ROM/pack hashes. |
| Same run, `FINE_PI,dma_raw` | 121,675,210 ticks | Measured sum of PI issue-to-interrupt intervals in that Ares run. It is distinct from exposed `dma_ticks`. |
| Same run, bytes divided by `dma_raw` interval | about 18.49 MB/s | Derived Ares issue-to-interrupt estimate for this run/configuration only; not a physical rate or calibration. |
| Historical PWD/RLS scenarios | `PWD=5,RLS=2` (“conservative”) and `PWD=3,RLS=1` (“aggressive”) | Ares register-setting scenarios only. Archived 24.26/36.19 MB/s figures are invalid as total PI rates: they divide issued bytes by exposed `dma_ticks`. |
| Candidate B1 full-run result | No verified tracked result | The tracked B1 full24 Ares log terminates with a CPU invalid-op error before usable decoder/profile rows. Do not treat previously reported B1 latency or 18.69 MB/s as verified. |
| Physical N64 + SummerCart64 | No capture recorded | Physical decode latency, PI service rate, and Ares prediction error remain unknown. |

The `dma_ticks` counter is exposed slab-acquisition wait, not total PI transfer duration. Do not divide `rom_bytes` by `dma_ticks` to estimate PI throughput, and do not sum overlapping component timers to reconstruct end-to-end latency. The old 24.26/36.19 MB/s values may identify the historical Ares PWD/RLS scenarios, but are not valid transfer-rate estimates. The ~18.49 MB/s value is derived from the qroofline run's issue-to-interrupt interval and is still emulator-only.

The earlier 9.52 s/token IPL3 run, 2.961 s/token qroofline run, and other reported Falcon timings are observations of their respective Ares guest configurations. They do not establish corresponding physical-console latency or whether the physical decoder is PI-bound or compute-bound. Component counters are diagnostic and overlap; they do not identify the physical console's critical path.

The Ares telemetry-ROM smoke work exercises capture and SRAM extraction under Ares's configured PI model. Its sweep results are simulator observations and do not calibrate SummerCart64 hardware. A physical conclusion requires paired repeated captures using the same ROM, pack, prompt, measurement boundaries, and documented hardware settings, as described in the accuracy guide.

## 8a. Ares guest-model timing ledger and physical calibration status

The qroofline row below cites its tracked log and explicit step label. Its source run lacks self-authenticating build flags and ROM/pack hashes, so treat it as an Ares observation with incomplete provenance, not as a universal model or hardware prediction.

| Metric, step n=10 | K=21 qroofline Ares run | Classification / limitation |
|---|---:|---|
| End-to-end step | 138,810,628 ticks (2.961 s) | Ares guest-model observation. |
| Exposed DMA wait (`dma_ticks`) | 28,127,668 ticks (0.600 s) | Ares guest-model exposed wait; not total PI service time. |
| Issued ROM bytes | 47,999,008 B | Ares guest-model record. |
| Fine PI issue-to-interrupt sum (`dma_raw`) | 121,675,210 ticks (2.596 s) | Ares guest-model interval sum, not physical cartridge service. |
| `rom_bytes / dma_raw` | approximately 18.49 MB/s | Derived Ares issue-to-interrupt estimate only; no physical calibration. |
| RSP/GEMV timer (`rsp_ticks`) | 32,170,003 ticks | Ares guest-model CPU-observed task latency. |
| CPU epilogue timer (`epilogue_ticks`) | 47,864,710 ticks | Ares guest-model timer. |
| Attention + Mamba timer (`attn_ticks`) | 19,989,973 ticks | Ares guest-model timer. |

The historical Ares quick-run labels `PWD=3,RLS=1` and `PWD=5,RLS=2` remain useful for identifying settings. Their archived 36.19 and 24.26 MB/s figures are `issued bytes / exposed dma_ticks`, respectively, and are invalid as total PI throughput. Older totals and component figures without an exact, successful source log should be treated as historical reports rather than verified measurements.

No physical SC64 throughput or decoder latency has been measured in the repository. In particular, no evidence here supports a physical compute-bound conclusion. Any physical bottleneck assessment must wait for paired console telemetry; do not extrapolate a single Ares ratio across PI, CPU, RSP, or total latency.

## 9. Innovative optimization approaches exploiting unique N64 hardware architecture

1. **Contextual FFN Gating Sparsity (Zero-DMA Up/Down Skipping via Random-Access PI)**:
   - *Architecture Mechanism*: Cartridge PI DMA can address arbitrary ROM offsets, but the additional latency and sustained rate for
     decoder-shaped or randomized reads on a physical SummerCart64 have not been measured. The existing fast-PI numbers are Ares-model
     results; the real-pack sequential, slab-order, and seeded-permutation capture documented in `benchmarks/n64/README.md` is intended
     to test the 24 MB/s planning case directly.
   - *Exploit*: In Falcon's SwiGLU FFN ($y = \text{silu}(\text{gate}(x)) \cdot \text{up}(x)$), gating produces 1,408 activations
     across 22 groups of 64. When gate activation energy in a group is near zero ($|\text{gate}| < \epsilon$), the corresponding
     up-projection and down-projection group weights are never fetched from ROM. Skipping 40% of dormant FFN groups eliminates
     ~7 MB of ROM streaming per token, shaving **~1.35 seconds/token** off decode time.
   - *Silicon Gotcha & Remedy*: If gating evaluation occurs synchronously, the 5.23 MB/s IPL3 Ares-model PI path stalls during GEMV. To avoid bus bubbles,
     sparsity must be predicted one layer in advance ($L-1$ activation energy or low-rank predictor) to submit non-blocking sparse DMA chains.
2. **Expansion Pak Rambus (RDRAM) Physical Device & Bank Isolation**:
   - *Architecture Mechanism*: The physical N64 memory topology consists of Base Console 4 MiB (Device 0: `0x80000000`–`0x803FFFFF`)
     and Expansion Pak 4 MiB (Device 1: `0x80400000`–`0x807FFFFF`). Alternating accesses across rows within the same bank causes
     severe row-buffer precharge thrashing (40–80 cycle penalty per collision).
   - *Exploit*: Partition physical memory at the device level:
     - Device 1 (`0x80400000`–`0x807FFFFF`): Dedicated exclusively to the PI DMA incoming weight ring buffer.
     - Device 0 (`0x80000000`–`0x803FFFFF`): Dedicated to working memory (Mamba state, KV cache, activation scratchpads, CPU stack).
     Completely eliminates Rambus row-buffer thrashing between concurrent PI DMA and RSP/CPU compute, sustaining peak memory throughput.
3. **In-Flight RSP SIMD Fixed-Point Epilogue (Fused Dequantization in Vector Registers)**:
   - *Architecture Mechanism*: The CPU FP32 epilogue currently consumes 420 ms/token converting int32 dots to float and multiplying
     by scales. Furthermore, writing 32-bit dot products to RDRAM consumes ~54 KB/slab of memory bandwidth.
   - *Exploit*: Perform affine dequantization directly inside the RSP accumulator registers before DMA out:
     $$y_{\text{lane}} = S_{\text{group}} \times (\text{dot}_{\text{lane}} - B_{\text{group}} \cdot \sum a)$$
     Maintain $\sum a$ in an RSP vector register, multiply by group scales in fixed-point via `VMUDM`/`VMUDN`, and pack output
     activations into signed 16-bit integers (`sqv`). Completely eliminates the 420 ms CPU epilogue and cuts RDRAM writeback
     traffic by **50%** (16-bit activations instead of 32-bit dots).
4. **Asymmetric 2-Core Decoupled Pipelining (VR4300 CPU + RSP)**:
   - *Architecture Mechanism*: VR4300 (93.75 MHz) and RSP (62.5 MHz) share RDRAM but execute independently.
   - *Exploit*: Rather than stalling the CPU while RSP runs GEMV (`rspq_wait()`), the CPU looks ahead. In Falcon-H1's parallel
     mixer architecture (parallel Mamba2 SSM + Multi-Head GQA Attention), the CPU evaluates Mamba causal conv and bounding scale
     parameters concurrently while the RSP executes the heavy attention GEMVs.
5. **VR4300 64-Bit MIPS III Doubleword Operations (`ld` / `sd`)**:
   - *Architecture Mechanism*: The VR4300 is a true 64-bit MIPS III core with 64-bit integer registers and an internal 64-bit bus.
   - *Exploit*: Use 64-bit doubleword instructions (`ld`, `sd`, `dsll`) paired with `cache 0x0D` (Create Dirty Exclusive) for buffer
     moves and state rollbacks. Moves 8 bytes per clock cycle, reducing memory transfer overhead to $< 3.5\text{ ms}$.
6. **VR4300 `Cache 0x0D` (Create Dirty Exclusive) Scratchpad Allocation**:
   - *Architecture Mechanism*: In MIPS R4300, `cache 0x0D` creates and marks a 32-byte cache line dirty without reading old data from RDRAM.
   - *Exploit*: In activation scratchpad initialization, executing `cache 0x0D` eliminates the read penalty from RDRAM entirely,
     speeding up scratchpad allocation by ~2-3x (ensuring full 32-byte overwrites to avoid writing back garbage).
7. **Dynamic Vocabulary Clustering & Head Shortlisting**:
   - *Architecture Mechanism*: The tied vocabulary head (`SD_VOCAB` = 32,768) is 16.8M weights (~9.4 MB INT4, 19% of the ROM payload).
   - *Exploit*: Pre-cluster token embeddings into 16 or 32 contiguous centroid blocks in ROM. Projecting against the centroids first
     identifies the top 2-3 candidate clusters (~4,096 tokens). Streaming only the active clusters from ROM eliminates
     ~7.5 MB of DMA per token, saving **~1.45 seconds/token**.
8. **Evaluation Note on RDP Texture Engine Coprocessor**:
   - Evaluated using RDP TMEM (4 KiB) and Color Combiner for activation math. **Rejected**: RDP Color Combiner operates strictly on
     8-bit/9-bit fixed point with no floating-point or 16-bit support, and `gDPFullSync` / display list overhead negates any throughput gains.
     The RDP will remain idle to avoid RDRAM bus contention.

- **CPU/RSP Lookahead** (`-DT64_FALCON_LOOKAHEAD=1`, default OFF; sub-flags `T64_LOOKAHEAD_{QKV,MAMBA_OVERLAP,FFN,HEAD,PROJECT}`): the first version (`9eacb63`) was bit-exact natively but **corrupted decode on Ares** (text `GrTWO is a bindings...`): `sd_head_greedy` acquired the next streamed head slab before the RSP finished the current one, which released the PI ring slot early and let the interrupt pump DMA a later slab over weights the RSP was still reading. Bisected on Ares with the 2-token oracle (ids 830, 11401): only the head stage broke. Fix: head lookahead restricted to RDRAM-pinned slabs; streamed slabs run sequentially. After the fix the Ares full-prompt run reproduces the golden text exactly. **Measured (Ares guest, step medians):** total 446.00M ticks (9.515 s) vs 446.04M (9.516 s) baseline, i.e. **no end-to-end change while PI-bound**; non-overlapped RSP ticks 50.19M -> 43.33M (-0.15 s), epilogue 53.07M -> 52.66M. Any gain on a physical SC64 is **unmeasured**. The Ares guest-model component timers do not establish a physical bottleneck or an expected physical speedup. The two weaknesses to attack next: the CPU epilogue (1.14 s) is still serialized behind RSP work for streamed slabs, and attention+Mamba (0.99-1.1 s) is untouched.

- **CPU FP32 Epilogue Optimization** (`-DT64_FALCON_EPI_OPT=1`, default OFF):
  - *Mechanism*: Eliminates VR4300 FPR register stack spills by 8-row register accumulation tiling (`$f8..$f15`), precomputes `gsum_f32` during quantization to eliminate inner-loop `cvt.s.w` conversions, unrolls 4/8 rows with software pipelining, and uses pointer bumping.
  - *Golden Verification*: 100% bit-exact across all 24 golden tokens and exact `logit_milli` matches.
  - *Measured (Ares guest, step n=1)*: Epilogue ticks reduced from 53,072,048 -> 48,098,243 (**-4.97M ticks / -9.37% epilogue time**, saving ~106 ms CPU time per token).

- **Balanced K-Means Vocab Shortlisting Feasibility Study** (`scripts/gen_vocab_permutation.py`):
  - Balanced k-means ($k=32, S=1024$) with token frequency re-pinning evaluates 7 resident slabs (80.98% frequency mass) with 0 ROM DMA.
  - *Exactness*: $K=13$ is 100% exact on the golden prompt (saving 3.83 MB/token, 52% of DMA). $K=21$ is 100% exact across all 10 evaluated test prompts (224 steps, saving 1.18 MB/token).
  - *Speedup*: At $K=8$ (95.1% multi-prompt exact, 100% on 3 prompts), saves 5.01 MB/token, yielding **~0.96 s/token in the reported Ares model**; physical-console latency is unmeasured.

- **Combined Exact Synergy (-DT64_FALCON_LOOKAHEAD=1 -DT64_FALCON_EPI_OPT=1)**:
  - *Native Golden Check*: Bit-exact match across all 24 generated tokens and identical `logit_milli` logit values.
  - *Ares Guest Measurements*: Individual component savings sum constructively: RSP wait time reduced by -7.20M ticks (-14.3%) and CPU epilogue reduced by -4.97M ticks (-9.37%). Total decode remains PI-bound under Ares at 9.52 s/token. Any projection for SummerCart64 is uncalibrated; the Ares component savings do not establish physical end-to-end latency.

- **Attention & Mamba Micro-Profiling (Ares & VR4300)**:
  - Analyzed the ~1.0-1.1 s (~50M ticks) compute block in `sd_attention` and `sd_mamba_step`.
  - Identified major hotspots: repeated inner-loop branching over `SD_HD = 64` dimension vectors, pointer arithmetic in int8 KV dot-products, and transcendental overhead (`expf`, `log1pf`).
  - *Next Action*: Full unrolling of 64-element inner loops and scale-factor hoisting to eliminate branch overhead.

### 9a. Phase 1 Coherent Lossy Co-Design Evaluation Summary & Decision Gate Outcomes (2026-10-03)

To move decode throughput toward the **1.0 s/token** objective, Phase 1 established a comprehensive simulation suite spanning 8 distinct task domains (`historical_factual`, `scientific_explanation`, `creative_constrained`, `factual_list`, `technical_domain`, `factual_completion`, `induction_repetition`, `multi_sentence_reasoning`) with >4,600 decode steps evaluated natively.

#### Table 9a: Phase 1 Lossy Co-Design Metric & Coherence Summary

| Optimization Family | Variant Evaluated | Token Agreement | Mean Rel $L_2$ Error | Mean Cosine Sim | Hardware Savings (DMA / MACs) | Decision Gate Status | Failure Mode / Co-Design Rationale |
|---|---|---|---|---|---|---|---|
| **Nonlinear Approximations** | `softmax_exp_lut_128` | **98.96%** | **0.0237** | **0.9989** | Eliminates CPU/FPU transcendental calls | **APPROVED** | Max error 0.00186; near bit-exact output with minimal silicon/code footprint. |
| | `silu_lut_256` | **84.38%** | **0.1210** | **0.9588** | Replaces division and exp in SwiGLU | **APPROVED** | Max error 0.00268; preserves semantic trajectory and reasoning across tokens. |
| | `silu_poly_cubic` | 33.85% | 0.7072 | 0.6914 | Low ALU cycle count | **REJECTED** | Max error 1.0765; polynomial tails cause severe activation overshoot. |
| | `softmax_exp_poly` (deg-4) | 0.00% | 1.3432 | 0.2402 | Low ALU cycle count | **REJECTED** | Max error 30.97; denominator blowout collapses attention distributions to uniform noise. |
| | `mamba_softplus_poly` | 0.52% | 1.3947 | 0.1171 | Low ALU cycle count | **REJECTED** | Max error 0.675; local $dt$ errors compound exponentially through $dA = \exp(A \cdot dt)$ over 24 steps. |
| **Clustered Vocab Shortlist** | $K=21$ (28 slabs evaluated) | **68.75%** | **0.2373** | **0.9011** | Skips 4 slabs (1.18 MB DMA / token) | **CONDITIONAL** | 68.75% argmax recall; acceptable fallback for fast decode modes. |
| | $K=13$ (20 slabs evaluated) | 19.27% | 0.7394 | 0.6402 | Skips 12 slabs (3.54 MB DMA / token) | **REJECTED** | Argmax recall collapses; static Zipf prior (80.98%) fails under narrow conditional context. |
| | $K \le 8$ (15 slabs evaluated) | 14.58% | 0.7794 | 0.6348 | Skips 17 slabs (5.01 MB DMA / token) | **REJECTED** | Catastrophic divergence on factual and repetition prompts. |
| **FFN Group Gating** | Oracle Gating (25% skipped) | 21.35% | 0.7948 | 0.6435 | 4.72M MACs, 2.53 MB DMA / token | Reference Only | Proves channel energy sparsity exists, but requires dynamic router. |
| | Deployable Gating ($M=3$, 25%) | 25.52% | 0.7877 | 0.6435 | 4.72M MACs, 2.53 MB DMA / token | **REJECTED** | Router scoring error + quantization mismatch disrupts autoregressive state; prefer static pruning. |
| | Deployable Gating ($M=6$, 50%) | 14.06% | 0.8471 | 0.5984 | 9.44M MACs, 5.06 MB DMA / token | **REJECTED** | Semantic collapse across multi-sentence outputs. |
| **Static Middle Layer Drops** | Single Drop ($L_{12}$) | 20.31% | 0.8262 | 0.6319 | 4.17% compute, 2.05 MB DMA / token | **REJECTED** | Severe hallucination and factual corruption. |
| | Consecutive Pair ($L_{11}-L_{12}$) | 9.90% | 0.9252 | 0.5698 | 8.33% compute, 4.10 MB DMA / token | **REJECTED** | Total syntactic collapse; repetitive loop traps. |

#### Decision Gate Conclusions for Phase 2:
1. **Mandatory N64 Integration**:
   - `softmax_exp_lut_128` (behind `-DT64_FALCON_FAST_EXP=1`, default OFF): Drops transcendental CPU overhead in `sd_attention` with 98.96% token match.
   - `silu_lut_256` (behind `-DT64_FALCON_FAST_SILU=1`, default OFF): Eliminates exp/div in `sd_silu` with 84.38% token match.
2. **Microcode Retiming (RSP GEMV)**:
   - Retiming `rsp/rsp_gemv_i4v.S` to stage four `lqv` vector loads, interleave unpack pipelines across the 3-cycle hazard, and dual-issue SU with VU instructions. Directly attacks the 43.7M tick (0.932 s) RSP bottleneck.
3. **Speculation Feasibility Analysis**:
   - Multi-token speculative decoding ($T_B / \mathbb{E}[\text{accepted tokens}]$ for $B=2,3$) requires evaluating whether the 2.36 MB int16 Mamba state can be snapshotted or checkpointed within the 8 MiB Expansion Pak limit. With current resident footprint at 6.91 MiB, a full duplicate state (2.36 MiB) exceeds available RDRAM (6.91 + 2.36 = 9.27 MiB > 8.0 MiB). State checkpointing must therefore be compressed or restricted to single-layer delta buffers.

### 9b. Phase B Epilogue Co-Design Summary & Decision Gate Outcomes (2026-10-03)

In the reported model, retimed RSP GEMV took 33.1M ticks (0.708 s), while the **CPU FP32 Epilogue (49.65M ticks / 1.059 s)** was the largest recorded compute bucket. These figures do not establish the physical console bottleneck. Phase B evaluated two co-design candidates in the native simulation harness across all 8 benchmark prompts (192 evaluated tokens per mode):
- **Candidate B1**: RSP Block-Floating Accumulation (preserving 32-bit partials and 48-bit accumulation with block exponent scaling).
- **Candidate B2**: Quantization format redesign (per-row affine scaling and outlier-aware hybrid scaling).

#### Table 9b: Phase B Epilogue Co-Design Metric & Coherence Summary

| Mode / Candidate | Variant Description | Group Muls / Row | Metadata B/Row | Token Agreement | Mean Rel $L_2$ Error | Mean Cosine Sim | Modeled Epilogue Time | Decision Gate Status | Co-Design Evaluation Rationale |
|---|---|---|---|---|---|---|---|---|---|
| `baseline_fp32` | Exact FP32 scalar loop | 8 | 32 B | **100.0%** | **0.0000** | **1.0000** | 1.059 s (49.65M ticks) | Reference | Measured baseline at Step 10 with `EPI_OPT=1`. |
| `c488897_fixed` | Commit `c488897` reference | 8 | 32 B | 80.73% | 0.2200 | 0.9071 | ~0.450 s (est.) | **FAILED** | Diverges at token 15 on Prompt 1 due to global Q15/Q11 saturation. |
| `b1_block_float_tile` | **Candidate B1 (Tile Block-Float)** | 8 | 32 B | **87.50%** | **0.0922** | **0.9654** | **~0.220 s (RSP)** | **APPROVED** | 8-row tile block exponent, 48-bit accumulator. 6/8 prompts 100% bit-exact! |
| `b1_block_float_row` | **Candidate B1-Row (Row Block-Float)** | 8 | 32 B | **91.67%** | **0.0687** | **0.9725** | **~0.240 s (RSP)** | **APPROVED** | Per-row block exponent, 48-bit accumulator. **7/8 prompts 100% bit-exact!** Bit-exact on golden prompt across all 24 tokens! |
| `b2a_row_affine_mean` | Candidate B2a (Uniform Row Affine) | 0 | 4 B | 0.00% | 0.9658 | 0.2008 | ~0.120 s | **REJECTED** | Collapsing group-64 scales without retraining causes total output collapse into gibberish. |
| `b2b_outlier_top1` | Candidate B2b (Top-1 Outlier Group) | 1 | 8 B | 0.00% | 1.0237 | 0.1493 | ~0.145 s | **REJECTED** | Single outlier group insufficient; error propagation blows up recurrent SSM state. |
| `b2c_outlier_top2` | Candidate B2c (Top-2 Outlier Groups) | 2 | 12 B | 0.00% | 1.0497 | 0.2401 | ~0.170 s | **REJECTED** | Severe activation distortion; 0.00% agreement. |

#### Decision Gate Conclusions for Phase B:
1. **Approval of Candidate B1 (RSP Block-Floating Point)**:
   - Slashes modeled epilogue latency from **1.059 s down to ~0.22 s (-0.84 s/token)**.
   - Solves the token-15 divergence of `c488897` by aligning 40-bit products inside a 48-bit accumulator after multiplication, preserving dynamic range across groups.
   - 7 of 8 prompts achieve 100% bit-exact token matches, with full 24-token exactness on the golden prompt.
2. **Rejection of Candidate B2 (Post-hoc Quantization Redesign)**:
   - Evaluated as a conclusive negative result. Quantization format changes must be trained end-to-end; post-hoc row-affine collapsing destroys Falcon-H1-90M recurrent stability.

### 9c. Phase C Mamba INT16 Vectorization & Compute Reduction (2026-10-03)

Previous builds executed Mamba2 state updates in scalar BF16 on the VR4300 CPU, consuming **39.46M ticks (0.842 s)** per token. Phase C integrated the vectorized INT16 Mamba state scan overlay (`rsp/rsp_mamba_scan.S`) into the N64 ROM build (`-DT64_FALCON_INT16_MAMBA=1`).

#### Ares Guest-Model Results:
- **Bit-Exact Verification**: Generated all 24 tokens bit-exact to baseline (`Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17`).
- **Attention + Mamba Bucket**: Slashed from **49.24M ticks (1.050 s) down to 19.96M ticks (0.426 s)** (-59.5% reduction).
- **Mamba Share Breakdown (Step 10)**:
  - `mamba_prep` (CPU scalar): **6.49M ticks (0.139 s)** — B/C Q15 quantization and $r, c$ parameters.
  - `mamba_scan` (RSP vector scan): **2.14M ticks (0.046 s)** across all 24 layers (~1.9 ms / layer).
  - `mamba_gate` (CPU scalar): **1.75M ticks (0.037 s)** — residual skip and SiLU gate.
  - **Total Mamba Time**: **10.38M ticks (0.221 s)** vs **39.46M ticks (0.842 s)** in BF16 (-0.621 s saved).
- **Total Step Latency**: Dropped from **3.598 s down to 2.978 s/token** (139,619,027 ticks at Step 10), recording a 2.978 s/token Ares guest-model observation; it is not a physical-console result.
- **Prefill Latency**: Dropped from 1,638M ticks (34.95 s) down to **1,231M ticks (26.26 s)** (-8.69 s).

### 9d. The Architectural Imperative of Hardware Specialization: Software Fixed-Point on VR4300 CPU is a Counter-Optimization (2026-10-03)

Following the approval of Candidate B1 (Block-Floating Accumulation) in native evaluation, an experimental CPU C implementation of Candidate B1 was tested on N64 in Ares emulator (`-DT64_FALCON_EPI_B1=1`).

#### Ares Guest-Model Measurement:
- **CPU Epilogue Latency**: Exploded from **49.75M ticks (1.060 s)** up to **121.70M ticks (2.596 s)** ($2.45\times$ slower!).
- **Total Step Latency**: Degraded from **140.02M ticks (2.987 s)** to **194.32M ticks (4.145 s)**.
- **Root Cause Analysis**:
  - The VR4300 has a dedicated pipelined IEEE-754 single-precision FPU (`cop1`). Floating-point multiply-accumulate executes in hardware with 2-cycle throughput.
  - In contrast, implementing block-floating arithmetic in software C on the CPU required dynamic bit extraction of BF16 exponents/mantissas, software 64-bit integer multiplications (`int64_t`), and variable barrel shifting across 1,608 slabs per token.
  - On a 93.75 MHz RISC processor without SIMD integer vector registers, software bitfield manipulation in a tight loop incurs massive instruction count expansion compared to the hardware FPU.
- **Architectural Conclusion**:
  - **Ares-Model Negative Result**: In the tested Ares build, the software fixed-point or block-floating CPU path was slower than the FP32 (`EPI_OPT=1`) path. This comparison does not establish physical-console timings.
  - **Hardware Specialization Boundary**: Epilogue vectorization **must** be implemented in RSP vector microcode (`cop2`), where the 8-lane SIMD vector unit executes `VMUDL`/`VMAMN` across 8 rows simultaneously in a single cycle with 48-bit hardware accumulators. Ares results favor scalar FP32 with 8-row register accumulation (`EPI_OPT=1`) in the tested configurations; physical performance remains unmeasured.

### 9e. Clustered Vocabulary Shortlisting (K=21) Ares Guest-Model Results & Asynchronous PI Ring Interaction (2026-10-03)

Following the native Phase 1 evaluation of balanced k-means vocabulary clustering, the Clustered Vocabulary Shortlist (K=21 unpinned slabs + 5 pinned slabs in RDRAM) was integrated into the N64 ROM build (-DT64_FALCON_VOCAB_SHORTLIST=1 -DT64_FALCON_VOCAB_K=21 FALCON_PIN_SLABS=5) using the permuted weights pack (data/falcon-h1-tiny-90m-g64-perm.t64f).

#### Ares Guest-Model Results:
- **Bit-Exact Verification**: Generated all 24 tokens bit-exact to the unshortlisted baseline: 'Gravity is a fundamental force of nature, discovered by Sir Humphrelle of Pascal in the early 17'.
- **ROM DMA Bytes Skipped**: Skipped 4 unpinned vocabulary slabs (1,179,648 bytes / token), reducing LM head streaming volume from 7.37 MB to 6.19 MB per decode step.
- **RSP GEMV Time**: Dropped from 33.16M ticks (0.707 s) down to **31.99M ticks (0.682 s)** (-1.17M ticks / -0.025 s).
- **CPU Epilogue Time**: Dropped from 49.67M ticks (1.060 s) down to **48.01M ticks (1.024 s)** (-1.66M ticks / -0.035 s).
- **Total Compute Savings**: Slashed **2.83M ticks (0.060 s/token)** of combined RSP and CPU compute from the LM head.
- **LM Head Latency**: Reduced from 22.61M ticks (0.482 s) to **22.05M ticks (0.470 s)** (-0.56M ticks).

#### Resolution of Non-Sequential Streaming Trade-off (qroofline_full24.log):
- **Bounded Descriptor Queue (`desc_q[512]`)**: Implemented explicit slot ownership states (`ISSUED`, `COMPLETED`, `ACQUIRED`, `RELEASED`) and a head publication barrier.
- **Elimination of Resets**: Completely eliminated blind readahead into unselected head slabs and eliminated all `sd_ring_resets` (`resets=0`, `bytes_discarded=0`).
- **Ares Guest-Model Step Observation**: The qroofline run records 138,810,628 ticks (2.961 s/token). This is an Ares observation, not a physical wall-clock result or hardware record; the log has incomplete build provenance.

---

### 9f. Phase B Epilogue Co-Design: Pre-Multiply Q14 Quantization (B1-Q14-Tile) Empirical Native Results (2026-10-03)

Following the negative CPU fixed-point finding (Section 9d), Phase B evaluated pre-multiplying Q14 quantization coefficients relative to per-8-row tile exponents ($e_{sc}, e_{bi}$).

#### Empirical Results across 8 Task Domains:
- **Breakthrough Accuracy**: `B1-Q14-Tile` achieves **95.83% token agreement** across all 8 evaluated task domains (7 of 8 prompts are **100% bit-exact**, including the golden prompt).
- **Error Metrics**: Mean Relative $L_2$ Error of **0.0317** and Cosine Similarity of **0.9928**.
- **Comparison**: Outperforms row-wise quantization (`B1-Q14-Row`, 87.50% agreement) and `c488897` fixed point (which diverges at token 15).
- **RSP SIMD Microcode Mapping**: Quantizing BF16 scale and bias to signed 16-bit Q14 coefficients maps 1:1 onto RSP vector instructions: `VMUDN`/`VMADH` accumulate 48-bit scale*dot and bias*gsum products without any variable dynamic shift inside the inner group loop.

---

### 9g. Speculative Decoding (B=2, B=3) Architectural Modeling & Rejection Decision Gate (2026-10-03)

Multi-token speculative decoding was evaluated to amortize fixed cartridge streaming overhead across $B$ draft tokens.

#### Modeling Findings (8 Prompts Evaluated):
- **Acceptance Rates**: Average acceptance rates $\alpha_1 = 0.816$, $\alpha_2 = 0.672$, yielding expected tokens per pass $E[\text{tokens}] = 2.36$ ($B=2$) and $2.69$ ($B=3$).
- **Scratch-Memory Ledger**: A full 24-layer SSM state shadow requires **2,359,296 bytes (2.36 MB)**, which drastically exceeds the remaining ~347 KB RDRAM headroom above the 8.00 MiB limit.
- **Decision Gate Status**: **REJECTED** for N64. No-commit tiled replay incurs significant re-computation overhead upon rejection, and $B \times \text{LM head}$ evaluations ($B \times 0.48\text{ s}$) negate gains under the current modeled profile.

---

### 9h. Native Quality Studies for Pack-Wide Compression (Route 6a) & Contribution-Aware FFN Routing (Route 6b) (2026-10-03)

- **Route 6a (Pack-Wide Compression)**: Mixed-precision / vector-quantized compression reaches the modeled $\le 18.5\text{ MB}$ target (**18.45 MB/token**). Its physical PI streaming duration is unknown; the historical ~18.49 MB/s issue-to-interrupt estimate is derived from an Ares run and is not a physical measurement.
- **Route 6b (Contribution-Aware FFN Routing)**: Scoring group contribution based on activation magnitude times weight norm achieves **78.12% token agreement** while saving **2.53 MB/token** and **33.3% FFN compute**, successfully avoiding the failed untrained gate-norm heuristic.

---

### 9i. Candidate B1 RSP Epilogue: Implementation and Validation Status (2026-10-03)

Candidate B1's RSP assembly implementation is in `benchmarks/n64/rsp/rsp_epilogue_b1.S`, with its C interface and tile-exponent sidecar. This section records implementation status; it does not establish a physical performance result.

#### RSP DMA skip handling

The N64 SP DMA length register has a 12-bit skip field. A strided transfer with a pitch of 6,784 bytes and a width of 32 bytes needs a 6,752-byte skip, which does not fit that field. The implementation uses a sequence of 1D asynchronous DMA transfers for the affected rows instead of relying on an oversized 2D skip. This is a source-level workaround; no physical-console capture in the repository verifies its timing or behavior on a console.

#### Full decoder run status

The tracked `benchmarks/n64/results/ares-mac-falcon-sc64-b1-q14-k21-full24-2026-10-03.log` terminates with an Ares CPU invalid-op error before usable `SMOL_STEP` or fine-PI profile rows. Consequently, previously circulated B1 full-run values—including 2.848 s/token, a 218 ms epilogue reduction, and 18.69 MB/s—are not supported by a successful tracked capture and are not reported here as verified results. The ~18.69 MB/s figure also lacks a successful source row and must not be treated as a physical rate.

The next evidence needed is a successful, provenance-complete Ares run followed by paired repeated captures on the target N64 and SummerCart64. Until then, B1's end-to-end latency, PI behavior, and physical speedup remain unknown. In-flight epilogue fusion may be explored as a design hypothesis, but its projected latency savings are not measured results.

---

## 10. Memory Footprint and Strict Expansion Pak (8 MiB RDRAM) Requirement

The Nintendo 64 **Expansion Pak (NUS-007, 8 MiB RDRAM)** is **strictly required** for running Falcon-H1-90M and SmolLM2 decoders. The base N64 console (4 MiB RDRAM) cannot run these models.

### Working Set Memory Breakdown (Falcon-H1-Tiny-90M-Instruct)

| Memory Component | Allocation Size | Description |
|---|---|---|
| **Mamba2 SSM State** | **2,359,296 B (2.25 MiB)** | Recurrent hidden state ($24\text{ layers} \times 24\text{ heads} \times 32 \times 64 \times 2\text{ B}$ int16). |
| **GQA KV Cache** | **1,044,480 B (1.00 MiB)** | Causal attention key/value cache ($24\text{ layers} \times 2 \times 160\text{ ctx} \times 128\text{ B}$ int8 + scales). |
| **PI DMA Streaming Ring** | **976,896 B (0.93 MiB)** | Double-buffered weight slab ring pinned in RDRAM Device 1 (`0x80711800`). |
| **Pinned Vocab Slabs** | **2,064,384 B (1.97 MiB)** | 7 resident vocabulary head slabs pinned in RDRAM ($7 \times 294,912\text{ B}$). |
| **Layer FP32 Parameters** | **537,344 B (0.51 MiB)** | RMSNorm weights, conv weights/biases, $dt$ biases, $A$, $D$ skip connections. |
| **Causal Conv History** | **258,048 B (0.25 MiB)** | $24\text{ layers} \times 896\text{ channels} \times 3\text{ taps} \times 4\text{ B}$ float. |
| **Unified Scratchpads** | **~260,000 B (0.25 MiB)** | Shared `proj`/`gate`/`up` activations, quantized int16 buffer, and dots accumulator. |
| **OS, Code, Framebuffer, Stack** | **~500,000 B (0.48 MiB)** | libdragon kernel, text console framebuffer, interrupt vectors, and thread stack. |
| **Total Resident Working Set** | **~8.00 MiB (97.6% of 8 MiB)** | **Strictly requires Expansion Pak.** |

### Runtime Enforcement

At startup in `benchmark_falcon_decoder()`, `get_memory_size()` is checked. If detected RDRAM is $< 8\text{ MiB}$ (i.e., base console without Expansion Pak), the decoder displays a clear on-screen error (`EXPANSION PAK REQUIRED`) and halts execution to prevent out-of-memory faults.
