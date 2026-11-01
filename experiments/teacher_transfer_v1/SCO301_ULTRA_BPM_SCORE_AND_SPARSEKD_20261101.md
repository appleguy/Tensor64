# SCO-301: real LFM → native Ultra16K BPM scoring and sparse byte-KD efficiency

**November 1, 2026.** Mission `f40a7b19-c5de-42db-b44f-091e60b48e08`. Lane M, owner-authorized CPU-only continuation. Status **REAL SOURCE TEACHER SCORES / C1 UNCLEAN / SCORING ONLY**. No new model/GPU execution, student training, curriculum expansion, checkpoint conversion or paid services. Existing DeepSeek Maya production process remains untouched.

## What changed

- `posttrained_byte_kd_torch_v1.py` gathers only *accepted* student KD positions **before** its complete 16,384-way softmax/first-byte aggregation. The original full-vocab normalization, conditional ordinary-byte distribution, qualified masks, EOS rules, CE loss and autograd derivatives remain unchanged. It does **not** convert first-byte KD into full-token KD.
- New independent dense-vs-sparse regression: **13 CPU unittest cases: 12 passed, 1 private-map fixture skipped**. New tests cover sparse/dense eligible rows, rejected specials, BF16 and exact gradients. **Final combined guard suite: 18 CPU tests, 17 passed and one intentionally skipped for an unavailable private map**, including strict binary gold-position replay and corrupted-header rejection (Windows memmap fixture lock corrected). In a synthetic CPU-only forward+backward benchmark, 256 student positions/8 admitted positions and two CPU threads: median old **22.1617 ms** versus new **2.8088 ms**, **7.890×** microbenchmark speedup; both loss difference and maximum gradient difference **0**. Softmax elements 4,194,304 → 131,072, **32×** fewer. Not an end-to-end training, accelerator, or model-quality result.
- Reanalyzed the **original official post-trained LFM BF16/Q8 full-native 660×128,000-way logprobs** with the existing static native Ultra16K first-hop byte-prefix projection, including all orphan/other-special mass. Original C1 binary scorer metadata, 606-entry eligibility mask and original official-tokenizer/map SHA pins were checked. No topK truncation occurred before full source normalization.

## Verified real teacher-score observations

| Measure | Value | Scope/interpretation |
|---|---:|---|
| Original scorer rows | 660 | 26 C1 contexts, BF16/Q8 paired order |
| Existing qualified ordinary first-byte positions | 606 | Previously validated source-scoped mask, **not production training** |
| Real Ultra16K first-hop residual mass, median (BF16) | 8.7088998e-7 | Fractional probability mass, ~0.0000871% |
| Residual mass, 95th percentile | 3.7746183e-5 | Among 606 qualified first-byte rows |
| Residual ≤ 0.005 for *both* BF16/Q8 | **604/606** | Two rows require residual rejection |
| Gold *teacher* token maps directly to exact Ultra gold ID | **582/606 (96.04%)** | Static source-ID mapping at original common prefixes, not full marginal exactness |
| Ultra gold under BPM BF16 top 32 | **517/606 (85.31%)** | Gold in top 128: 558/606 (92.08%) |
| Ultra gold with zero BF16 BPM first-hop probability | **0/606** | 16 have probability <1e-6; 49 Ultra ordinary vocabulary IDs lack any source first-hop mapping |
| Projected top-32 probability retained | **96.02% mean, 99.24% median** | Minimum only **6.73%**, so fixed top32 is unsafe as a general truncation |
| Projected top-64 / top-128 mean retained | 97.36% / 98.24% | Measured real projected probabilities, before FP16 compression |
| Mean KL(BF16 ∥ Q8), original native 128K | **0.01396965 nats** | Independently recovers original precision-ladder ~0.01396974 |
| Mean KL(BF16 ∥ Q8), first-hop conditional Ultra16K | **0.01441465 nats** | Scoring-only distributional comparison, not student quality |
| Probability mass assigned to Ultra PAD=1 | **exactly zero** | Preservation of EOS/PAD special-token boundary |

The original real BF16/Q8 conditional Ultra16K distributions remain **approximations** because a student token may require several teacher-native tokens. A small explicit residual *does not* prove that the chain-completion approximation is exact. In particular, 24 gold-token source mapping mismatches and 49 unreachable Ultra vocabulary IDs require targeted coverage/chain work, not silent relabeling. Native LFM `<|im_end|>` and Ultra document-end EOS remain different; the teacher EOS score rows are diagnostics and must not become Ultra EOS training targets.

## Adaptive top-K cache sizing, measured real BF16 C1

Of the 606 first-byte-qualified positions, use only the **604** whose BF16 first-hop residual is ≤0.005. Retain exactly the specified cumulative *projected student* probability mass, **after** full original 128K teacher softmax and 16K projection.

| Mass retained | Mean K | Median K | P95 K | Idealized bytes/row | Analytic ratio vs dense 16K FP16 |
|---|---:|---:|---:|---:|---:|
| ≥99% | 248.51 | 26.5 | 1344.6 | 998.0 | 32.8× |
| ≥99.5% | 427.48 | 51 | 2206.85 | 1713.9 | **19.1×** |
| ≥99.9% | 1142.88 | 291 | 4715.85 | 4575.5 | 7.16× |

The analytic payload assumes `K × (u16 ID + FP16 probability) + FP32 tail`, compared against 32,768 B/row for dense FP16. It excludes framing/index overhead, quantization error, throughput and I/O. The explicit tail is a *grouped* probability bucket: it preserves mass but discards the within-tail probability structure. The existing `experiments/t64_quality/kd_loss_v1.py` already supports a tail-group CE/KD loss and normalized **per-labeled-position** KD mixing; reuse and adapt that tested math rather than introducing a second loss. Any actual writer must bind the exact original student replay hash/absolute position, preserve EOS and source lineages, reject unqualified rows, and independently compare dense/compact gradients.

**Leading next challenger:** 16K first-hop BPM with adaptive ≥99.5% target mass and explicit tail, plus a dense fallback for high-entropy cases. Compare against matched CE and 258-event first-byte KD on authorized disjoint shards with equal training positions/optimizer/seeds and measured nonzero KD *dose*. Reject any apparent win that vanishes on source-disjoint held-out evaluation, decoding coherence, repetition rate or physical N64 tokens/sec.

## Remaining gates, ranked

1. **Global C1 source disjointness:** residual historical/legacy, source-family, semantic and all-turn leakage checks must pass before any C1 student training. Existing scoring approval is not training approval.
2. **24 direct gold-map mismatches and 49 unreachable vocabulary IDs:** quantify continuation cases with real teacher-native conditional scoring; verify teacher-induced Ultra token probabilities beyond one teacher token. Compare the paper's multi-token path and an independently implemented exact/approximate oracle on a *small* source-qualified panel. Do not assert the paper's >99% exactness rate for this model pair.
3. **Measured KD benefit:** earlier SCO-339 matched 499-document CE 1.5512024 versus partial KD 1.5504490 bits/byte; preregistered -0.005 gain not met. That old partial-dose arm is not a post-trained LFM/BPM experiment. Greedy CE text mechanical repetition (16/20 at ≥50% repeated 4-grams) and unpaired KD generation remain open. Prior 8K vs 16K contrast is training-budget-confounded.
4. **Trainer efficiency:** exercise position sparse-gather in the real trainer with accepted dose telemetry and per-position KD mixing, benchmark actual **student** backward/optimizer tokens/sec and peak VRAM on an independently admitted GPU1/2. Keep original CE controls and distinct training roles.
5. **Teacher throughput:** prior BF16 exact-length batching 1.10–1.12× faster but changed full logprobs by up to 3.729 nats. Do **not** use batch>1 for authoritative scoring without identifying and fixing conditioning/kernel differences and proving probability parity. Continue original verified unbatched source scorer.

## Immutable source/evidence

- Original BF16 native full-logp SHA256 `0fcbd78a8ac1757e94161fae8ba4bf5f662cefac8bec797b0931a0745bdf44aa`; official LFM Q8 output SHA256 `97118609f80386510f50008ad0905efad090ad752d853275a29d076e065d7562`.
- Original LFM→native Ultra16K map SHA256 `9c6db7ff93bb9801f57466705f08e3de9d460122036e568e7380607b47b8e3c7`; first-byte C1 eligible mask SHA256 `499d4cec57f5b623265bdd87b26cb5d01528e54d1b3d50c51c921b32f242b680`.
- Aggregate-only receipts, hashes: `precision_runtime_20261101/ultra_bpm_c1_realscores_20261101/`:
  - `BENCHMARK_256_8.json`: `fbb7bc6ee2d0713bb05f98e38bbc6154a4745ef35601e8a86a210f1e1e0b374f`.
  - `REAL_ULTRA_BPM_C1_BF16_Q8_20261101.json`: `e61d9df8a2c2f6a3edd64a8bf10ff4df3a6ac3236cfeab33244e6ee738a704d6`.
  - `REAL_BPM_GOLD_ALIGNMENT_20261101.json`: `11c3c45164da5ec7cb1058214abc20334a818c1680cb15913c3cc5973f90e59a`.
  - `REAL_BPM_ADAPTIVE_TOPK_20261101.json`: `7a5d668c91f8f94ea55741a3fb68535c8bb9ab4942a34268e8e19209ceb184ed`.

Source scripts in the same `experiments/teacher_transfer_v1` directory: `measure_native_ultra_bpm_c1_v1.py`, `measure_ultra_bpm_gold_alignment_c1_v1.py`, `measure_ultra_bpm_adaptive_topk_c1_v1.py`, `bench_sparse_byte_kd_v1.py`. They validate input SHA and create a new output only. The raw per-row source logits/text and private runtime traces remain on the owner-authorized WRX80 F/E drives; no item-level source content was committed.

**References:** Phan et al., ICLR 2026 (cross-tokenizer likelihood scoring, https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html); Wang et al., 2026 Byte-Prefix Marginalization (https://arxiv.org/abs/2607.22334); Singh et al., ACL 2026 (byte-level distillation, https://aclanthology.org/2026.customnlp4u-1.9/). Literature results are external; none is represented as a Tensor64 observed quality improvement.
