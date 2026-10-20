# Engram-table learning + teacher tokenizer transfer survey (2026-10-19 PDT, Sonnet medium)

Research only (WebSearch/WebFetch; no GPU, no downloads). Labels: REPORTED = from the source; ANALYTIC = arithmetic on repo facts; HYPOTHESIS = untested.
Limits: searches returned abstracts and some HTML sections only; the DeepSeek Engram paper body (optimizer, LR, collision handling) was NOT read, only its abstract and repo README. Late-2026 model coverage is thin (see Q2).

## Verdict (short)
- **Do not change our 8K tokenizer for N64 reasons.** Do not transfer a teacher onto our tokenizer first either: use cross-tokenizer distillation (ALM) from an unmodified teacher straight into the existing 8K student. Teacher vocab size is irrelevant to the N64, because the teacher never ships.
- Engram: the trainer already has multi-head hashing, collision telemetry, INT8/INT4 row QAT and `engram_lr_mult` (`engram_v2.py`, `train_t64cs.py:351`). Missing are statistics-based initialisation, an SCONE-style generator-then-precompute path, and sparse-optimizer ablations.

## Q1. Learning engram / n-gram tables
| Technique | Evidence | Cheap here? |
|---|---|---|
| SCONE: train a transformer over frequent f-grams (n up to 5, top-S by frequency), jointly with the main model; after training precompute every f-gram embedding into an offloaded table | REPORTED: OLMo-1B + 1B f-grams scores 57.0 vs 56.8 for OLMo-1.9B; 1.3B + 10M f-grams ties 1.9B. Gain keeps growing from 512K to 100M f-grams and saturates at K=4. AdamW, wd 0.1, lr 2e-4. Table is 16-bit; quantization not studied | Medium. Decouples the table's training from its deployed size. The generator is training-only compute, and the deployed table is a plain lookup (fits our SD model). |
| DeepSeek Engram: multi-head hashed n-gram tables, hidden-state-gated fusion, tokenizer normalisation (case/Unicode folding) | REPORTED (abstract and secondary write-ups only): U-shaped MoE-vs-memory allocation, 27B scale; folding raw token IDs by textual equivalence shrinks the effective vocab by 23%. Collisions and optimizer details NOT verified | Already implemented (`engram_v2`). Normalisation folding is new and cheap. |
| Memory layers / PKM (Berges et al., ICML 2025, arXiv 2412.09764) | REPORTED: beats dense models with more than 2x compute, largest gains on factual tasks; up to 128B memory params | Low. Needs learned-key lookup at inference; our tables are address-by-hash for SD prefetch. |
| kNN-LM / infini-gram statistics init (corpus counts to prior rows) | Not verified in this session. HYPOTHESIS: seeding rows from unigram/bigram conditional statistics (e.g. an SVD or logit-lens projection of next-token counts) gives rare rows a non-random start | Cheap: a one-off count pass over our training corpus. |
| Distillation into tables | No direct prior art found. HYPOTHESIS: add teacher-KD loss on the Engram-augmented student so tables absorb teacher n-gram knowledge | Follows from KD run (Exp 1). |
| Sparse optimizer / LR | SCONE uses plain AdamW. Only in-repo evidence: `engram_lr_mult=5.0` is used. HYPOTHESIS: rows seen rarely under Adam get tiny, noisy updates; try SparseAdam or row-wise Adagrad | Cheap ablation. |
| Collisions | In repo: K heads, per-order collision estimates | Already done. |
| Quantized tables | In repo: per-row INT8/INT4 STE QAT | Already done. |

## Q2. Teacher tokenizer transfer
- **ZeTT** (Minixhofer et al., NeurIPS 2024, arXiv 2405.07883): a hypernetwork predicts embeddings for a new tokenizer. REPORTED: near-original quality, and the gap closes with under 1B tokens of continued training. tokenkit notes the hypernetwork training code is still in progress, and only the FVT heuristic ships.
- **ALM** (Approximate Likelihood Matching, arXiv 2503.20083, NeurIPS 2025) and **tokenkit** (github.com/bminixhofer/tokenkit, Apache-2.0, JAX with TPU and GPU, Python <=3.10). REPORTED, Gemma2-2B moved to the Qwen2 tokenizer: original 58.0, ALM 55.1, ALM+SFT 54.9, SFT only 51.6, MinED 53.0, DSKD 51.6. About 3 points are lost even between two ~150K vocabs. Setup: LoRA, batch 64 x 512 tokens, 20k steps, 5-10 h on TPU pods. ALM also does cross-tokenizer teacher-to-student distillation directly (OpenMath2 distilled into Gemma2-2B), which is our use case.
- **FOCUS, WECHSEL:** embedding-initialisation heuristics. ZeTT reports that such heuristics alone perform near chance on decoders. They were not read in depth here.
- **Teachers** (HF configs checked): Qwen3.5-0.8B, 24 layers, d1024, **vocab 248,320**, tied embeddings (Qwen3.5 small series dated 2026-03-02 per a Medium report, dense 0.8/2/4/9B); MiniCPM5-1B, **vocab 130,560**, d1536, Apache-2.0 (a listing reports about May 2026). Search found no Qwen4 and no verified sub-1B release for Sep-Oct 2026. Treat anything newer as unverified.
- Compute (HYPOTHESIS): 0.8B teacher in bf16 is about 1.6 GB, which is easy on 24 GB. The ALM student run is small because our student is far smaller. The main extra cost is aligning chunks between the 248K and 8K tokenizers.
- Cost of transferring the *teacher* onto the 8K vocab: an 8K vocab is about 30x smaller than 248K, so the loss would likely exceed ALM's ~3 points (HYPOTHESIS). It is also unnecessary, since ALM does not require the teacher to change.

## Q3. Changing OUR tokenizer (ANALYTIC; assumes head cost scales linearly with vocab at d512, from the measured 34.4 ms at 8,192)
| Vocab | Head ms/token | Head weights INT8 | Share of a 1 s/token budget (1 tok/s) |
|---|---|---|---|
| 8,192 | 34.4 (MEASURED-PHYS) | 4.2 MB | 3% |
| 16,384 | ~69 | 8.4 MB, does not fit the 7.6 MB RDRAM limit | 7% |
| 32,768 | ~138 | 16.8 MB, must stream (~1.1 s at 14.7 MB/s if fully re-read) | 14% |
| 248,320 | ~1,040 | 127 MB | over budget |

Bytes-per-token gain from 8K to 32K is roughly 10-20% for English (HYPOTHESIS, not measured). That reduces tokens per text by the same fraction, while the head cost per token rises 4x. At 8K the head is already one of the largest fixed costs. Factorised or adaptive-softmax heads and top-K shortlists reduce the cost, but the repo's own history says the shortlist was exact only at K=25 (`60a76e6`). Vocab trimming of a big tokenizer to 16-32K is possible but does not help here: the table above shows 16K+ fails the fit or budget before any quality gain is counted. Verdict: keep 8K. Revisit only if a measured head cost (a physical probe) disagrees with linear scaling.

## Ranked experiments (max 3)
1. **Cross-tokenizer KD with ALM into the current 8K student.** Method: tokenkit ALM loss, teacher Qwen3.5-0.8B (or 2B), LoRA-free full student training on our corpus. Code: tokenkit (reimplement the ALM loss in PyTorch in `train_t64cs.py`; the tokenkit guide covers this). Compute: one 24 GB GPU for a small student; the teacher forward is the cost. Control: same student, same tokens, no KD. Acceptance: val NLL beats control by more than the 95% CI on the held-out set, plus cloze instrument not worse; a result inside the CI is a null.
2. **Table-init and optimizer ablation** on engram_v2 L150. Method: count-based row init (kNN-LM/infini-gram style), plus SparseAdam / row-wise Adagrad vs current AdamW with `engram_lr_mult=5`. Compute: cheap, reruns of a single config. Control: the L150 val NLL of 3.1695 (1B tokens). Acceptance: lower val NLL than 3.1695 at equal tokens; check the cloze instrument and the touched-row fraction.
3. **SCONE-style generator-then-precompute tables.** Method: small transformer over hashed f-gram token sequences trained jointly, then precompute rows and INT8-quantize for the SD layout. Compute: moderate (extra training-only transformer). Control: current direct-trained tables at equal deployed bytes. Acceptance: lower val NLL at the same deployed table size, with cloze not worse, and quantization loss measured separately.

## Sources
| Item | URL | Date / version | License |
|---|---|---|---|
| SCONE | https://arxiv.org/abs/2502.01637 | 2025 (v2) | arXiv |
| DeepSeek Engram | https://arxiv.org/abs/2601.07372 ; https://github.com/deepseek-ai/Engram | 2026-01 | Apache-2.0 (repo); model license separate |
| Memory Layers at Scale | https://arxiv.org/abs/2412.09764 | 2024-12 / ICML 2025 | arXiv |
| ZeTT | https://arxiv.org/abs/2405.07883 | NeurIPS 2024 | arXiv |
| ALM | https://arxiv.org/abs/2503.20083 | NeurIPS 2025 | arXiv |
| tokenkit | https://github.com/bminixhofer/tokenkit | checked 2026-10-19 | Apache-2.0 |
| Qwen3.5-0.8B config | https://huggingface.co/Qwen/Qwen3.5-0.8B | checked 2026-10-19 | not checked |
| MiniCPM5-1B config | https://huggingface.co/openbmb/MiniCPM5-1B | checked 2026-10-19 | Apache-2.0 (per a secondary guide) |
