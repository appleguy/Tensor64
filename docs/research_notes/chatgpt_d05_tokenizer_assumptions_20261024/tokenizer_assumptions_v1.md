# Tensor64 student tokenizer under teacher-selection v3: assumption audit and pre-registration decision
**Date:** 2026-10-24 PDT. **Lane:** M, Models & Quality. **Scope:** read-only review of the Tensor64 repository and public research; no repository changes, downloads, GPU activity, private-data access, other hosts, or physical hardware use. **Status:** recommendation, NOT a tokenizer/model freeze.

## Executive decision
**Keep 16,384 as a design ceiling and first quality challenger, but do not freeze the existing Qwen-derived 16K as the sole student tokenizer, nor select a teacher using its apparent compatibility advantage.** Freeze the *evaluation protocol and 8K CE anchor* first. CPU-screen 8K/12K/16K teacher-independent and teacher-derived alternatives; choose a new final student tokenizer only after the teacher-selection v3 capability/quality stage, using a matched, byte-budgeted quality trial. A 16K teacher-derived tokenizer with a separate-input rank-128 output head is a sensible **conditional default for the trial**, not an established quality optimum or N64 deployment configuration. Maintain a credible 12K then 8K fallback. Cross-tokenizer sequence-level/hard-label KD is a real route for all three sizes.

The key inversion: tokenizer alignment is a **teacher-cache engineering cost** and one possible *soft-label approximation error*, **not a proved teacher-quality or KD-transfer coefficient**. A smarter teacher with 88.1% boundary agreement can beat a weaker one at 90.8%; we do not have Tensor64 student evidence resolving that comparison. Conversely, it would be unwise to discard a cheap exact Qwen-compatible soft-target path until tested.

**Decision owners:** t64-codesign may apply these proposals to the draft. t64-training owns frozen manifests, paired comparisons and later GPU admission. Teacher evaluation remains v3, with no 9B legacy default control and no arbitrary speed/top-32 exclusions.

## 1. Evidence classes, repository baseline, and definitions
The following numerical results are **REPO-REPORTED**, inspected in tracked repository notes, not rerun in this task. Their measurements sometimes relied on private data or hardware runs documented by other agents. This task did **not** access that private content. **CITED** means an external publication; **ANALYTIC** means a computation from explicit assumptions. Neither is new physical/GPU evidence.

Repository notes inspected:
- `docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md` (includes later Part 2 amendment)
- `docs/research_notes/2026-10-23_tokenizer_design_packet_v1.md`
- `docs/research_notes/2026-10-20_vocab_cost_n64_v1.md`
- `docs/research_notes/2026-10-24_q16_head16k_prereg_review_v1.md`
- `AGENTS.md`, `docs/PORTFOLIO_LANES.md`, and N64/codesign evidence-routing skills.

**Terminology:**
- *Boundary coverage:* fraction of student token ends sharing a teacher token end on the sampled gold text. It is NOT teacher probability mass.
- *Exact occurrence coverage:* share of **observed teacher-token occurrences** whose decoded token string is an entry in the student vocabulary. This is NOT softmax probability mass either.
- *P1:* existing byte/string-based projection of available teacher top-k logits onto a student vocabulary, with approximations for mismatches.
- *BPB:* negative log-likelihood bits divided by the **same original UTF-8 byte count**, with documented EOS, BOS, normalization and segmentation rules. Cross-tokenizer perplexity per token is not comparable.
- *BPT:* bytes per student token, an efficiency/sequence-length metric, not sufficient evidence of quality.

### 1.1 Existing tokenizer rows (REPO-REPORTED, CPU on other agents' frozen excerpt sets)
The train-style common set has 1,920 excerpts / 1,925,493 bytes. The common comparison for frozen 8K vs Qwen-mix uses 484,460 vs 449,879 student tokens. The 16K artifact uses Qwen's NFC, regex pre-tokenizer and ByteLevel decoder, but is NOT tokenization-compatible with the current frozen 8K's normalization/GPT-2 regex simply because both include byte entries. Round-trip tests passed on the specified corpora (NFC caveat).

| Student | Common BPT | Common boundary coverage vs Qwen | Web / chat BPT | Common student tokens | Interpretation |
|---|---:|---:|---:|---:|---|
| Frozen 8K | 3.975 | 81.59% | 3.927 / 3.868 | 484,460 | Valid baseline; incompatible soft labels require mapping |
| Qwen-mix 8K | 3.861 | 81.88% | 3.796 / 3.946 | 498,717 | Exact Qwen-token-string subset, yet **worse common compression** than existing 8K |
| Qwen-mix 12K | 4.119 | 87.35% | 4.043 / 4.206 | 467,453 | Important budget compromise |
| Qwen-mix 16K | 4.280 | 90.77% | 4.201 / 4.373 | 449,879 | 7.14% fewer tokens on common than frozen 8K; ~7.67% more BPT |

On a **different validation distribution**, the repo reports +6.2% (12K) and +10.1% (16K) BPT. **Do not interchange** that validation statistic with the common-excerpt 7.67% BPT calculation. The paired bootstrap intervals in the design packet apply to the sampled documents, not a quality distribution and not domain shift. The Qwen-mix 8K common BPT regression is a useful counterexample to “teacher-derived automatically means better”.

### 1.2 Cross-teacher compatibility is not a teacher ranking (REPO-REPORTED)
| Teacher tokenizer | Frozen 8K student-boundary coverage | Qwen-mix 16K coverage | Qwen-mix 16K exact teacher-token occurrence coverage | Evidence limit |
|---|---:|---:|---:|---|
| Qwen3.5-35B-A3B Base | 81.59% | 90.77% | 92.21% | 16K designed from Qwen; optimistic for this teacher by construction |
| Nemotron-3.5-Lightning-30B-A3B Base | 81.24% | 89.53% | 90.99% | EOS mapping previously flagged for review |
| Gemma-4-26B-A4B Base | 80.59% | 88.11% | 90.49% | SentencePiece adapter for soft-target P1 not implemented |
| LFM2.5-8B/24B Base | 81.44% | 88.55% | 90.14% | Both are confirmed to share a tokenizer |
| Ling-3.0-tiny Base | 81.40% | 89.79% | 91.60% | Not a demonstrated superior teacher |
| OLMo-Hybrid-7B | 80.38% | 88.37% | 89.67% | Later note confirms real tokenizer SHA equals earlier proxy, superseding proxy warning |

**Corrections to stale readings:** LFM tokenizer was obtained in the repo's later Part 2 and is **not** disqualified for absent tokenizer; OLMo-Hybrid's earlier proxy was subsequently confirmed byte-identical. Do not reproduce the Part 1 candidate-status table as current. At 8K, measured teacher-boundary coverage among Qwen/Nemotron/Gemma spans only ~1 percentage point, supporting teacher-agnostic selection. At 16K the 2.66-point spread is partly by construction, not a teacher capability gap.

These tables track empirical boundaries and token strings, NOT (i) projected teacher logit probability support, (ii) teacher omitted top-k tail, (iii) KL or BPB after transfer, (iv) instruction quality, or (v) actual new-head N64 execution.

## 2. What vocabulary-size research says at 50–200M
**CITED, not Tensor64-specific.** The strongest directly relevant scaling study, Tao et al. (NeurIPS 2024), fitted vocabulary-size relations using *non-vocabulary* model sizes from **33M to 1.13B**, vocabulary sizes 4K–96K, and ~3B-scale downstream verification. Their `N_vocab,opt ~ N_nonvocab^0.83` is an **allocation tendency conditioned on FLOPs and data**, not a published numerical optimum for a d=512, 90M, N64 quantized student. They explicitly show 302M models shifting an optimum from **16K to 10K when data becomes scarce**, and to **24K** with overtraining. Thus the actual training-byte/data regime and rare-token support matter. Source: https://arxiv.org/html/2407.13623v3 ; proceedings: https://proceedings.neurips.cc/paper_files/paper/2024/hash/cf5a019ae9c11b4be88213ce3f85d85c-Abstract-Conference.html .

Huang et al., **Over-Tokenized Transformer** (ICML 2025), find gains from *decoupling enlarged input multi-gram vocabulary and ordinary output vocabulary*, not simply doubling the decoder softmax rows. Source: https://proceedings.mlr.press/v267/huang25bb.html . For Tensor64 this strengthens a cheap **input-side n-gram/Engram** alternative that does not force 16K full-rank output logits; its “no additional cost” statement must not be imported literally onto a constrained N64 input-gather/lookup/cache path.

Lotz et al., **Beyond Text Compression** (ACL 2025), find intrinsic compression metrics alone are weak proxies for downstream quality, including relatively small effects in English-only tasks and larger cross-language differences. This undercuts choosing 16K based only on BPT and boundaries. Source: https://aclanthology.org/2025.acl-long.1546/ . Takase et al. (Findings ACL 2025) also observe larger-vocabulary gains, but in larger/general LMs; no proof of a Tensor64 optimum: https://aclanthology.org/2025.findings-acl.57/ . Zipf/rare-token diagnostics offer another cheap lens beyond compression (He et al., EMNLP 2025): https://aclanthology.org/2025.emnlp-main.1421/ .

**Tokenizer-free models are real but do not erase byte-by-byte deployment costs.** MambaByte models raw bytes using recurrent selective state; a speculative/tokenized draft decoder gave **2.6x speedup relative to its own byte baseline** in that paper, not on N64: https://arxiv.org/abs/2401.13660 . Byte Latent Transformer (BLT) groups bytes into entropy-based variable patches and compares favorably at up to 8B parameters and 4T bytes: https://aclanthology.org/2025.acl-long.453/ . These are important architectural counterexamples to “subwords are mandatory”; neither is a drop-in 90M, RSP GEMV, 8 MiB RDRAM implementation. A plain 256-byte output head would multiply decoding steps substantially absent patching/speculation.

**Analytic parameter ledger** for nominal total `P=90,000,000`, `d=512` (no biases, any precision; 1K=1024 rows; assumes count includes these layers):
| Geometry | Parameters | Share of nominal 90M | Caveat |
|---|---:|---:|---|
| 8K tied input/output full-rank matrix | 8192×512 = **4,194,304** | **4.66%** | Same matrix counted once |
| 12K tied full-rank | 12,288×512 = **6,291,456** | **6.99%** | +2,097,152 (+2.33 percentage points of 90M) vs 8K |
| 16K tied full-rank | 16,384×512 = **8,388,608** | **9.32%** | +4,194,304 (+4.66 points) vs 8K |
| 16K **untied** full-rank input + output | 2×8,388,608 = **16,777,216** | **18.64%** | Counts two matrices, not one |
| 16K rank-128 output only | 512×128 + 128×16,384 = **2,162,688** | **2.40%** | Cannot also claim tied full-rank input “for free” |
| 16K separate full-rank input + rank-128 output (A9) | 8,388,608 + 2,162,688 = **10,551,296** | **11.72%** | Repo head-probe A9 geometry, output and input distinct |

The repo's current measured training candidates are **~112–116M**, not literally the hypothetical 90M used in this request; percentages above are a 90M *design thought experiment*. If total size must stay 90M, added vocabulary capacity displaces body capacity; if body parameters are held fixed instead, total model size grows and the above percentages should be recomputed with that new denominator. A low-rank head trades representational capacity for output-side speed/storage and must be explicitly ablated.


## 3. Cross-tokenizer distillation: the evidence does **not** equate boundary disagreement to transfer loss

### 3.1 What can be concluded mathematically
The reported **9–19% unmatched student token boundaries** (roughly 9.2–19.6% depending on tokenizer and teacher) means that, at those positions, reading a teacher's **single observed next-token row at the same end position** is impossible without extra alignment work. It is a coverage limitation of a **particular cache/projection scheme**, not a percentage of examples “lost” and certainly not a ~9–19% quality penalty.

There is **no nontrivial universal conversion** `boundary mismatch q -> delta_KL`, `delta_BPB`, or `delta_accuracy`:
1. Two tokenizers can disagree at every interior boundary yet assign the *same distribution over complete byte strings* under an exact autoregressive marginalization. Transfer loss could be zero in the infinite-capacity, exact-scoring ideal.
2. Even high empirical boundary agreement can conceal arbitrarily poor soft-label projection if significant teacher probability is assigned to multi-token completions, the teacher's top-k tail is omitted, or normalization/special-token semantics differ. Without a lower support bound, KL can be unbounded.
3. The *probability-weighted* error depends on teacher probabilities **at the relevant prefix**, not occurrence frequencies on gold text. Different tokenizations also leak implicit “not this longer token” conditioning; a byte-string match is not necessarily an unbiased conditional event.
4. A hard/sequence-label objective can completely bypass teacher next-token vocab alignment: tokenize the **same teacher-generated original bytes** with the student and train CE. This sacrifices soft distribution information but not by a computable fraction from the boundary metric.
5. The student has far fewer parameters; its own representation bottleneck, training mix, CE/KD balance and target-cache fidelity can dominate tokenization effects.

Concrete audit requirement: calculate **per-token KL or log-likelihood calibration only after** the same teacher context, EOS policy, top-k support, omitted tail and student-byte event are made comparable. Use teacher logits/likelihoods when later authorized, rather than calling the repo's “exact occurrence” metric “mass.” “0 probability” for an unmapped vocab id is a cache artefact, not evidence that the true teacher assigns zero byte-sequence probability.

### 3.2 External methods and what they actually buy
- **ULD**, Boizard et al. (2024/2025), applies optimal-transport/Wasserstein-style alignment across output spaces. Cross-tokenizer KD feasible without a shared vocabulary, but semantic transport costs and score calibration cannot be assumed free. https://arxiv.org/abs/2402.12030
- **MinED** is an edit-distance-based sequence/vocabulary alignment used in FuseChat-style cross-tokenizer fusion; string closeness is a heuristic and can misallocate semantic/probability support, especially for split words and different scripts. Paper context: https://aclanthology.org/2025.emnlp-main.1096/ ; comparative treatment https://arxiv.org/html/2502.11104v1 .
- **DSKD**, Zhang et al., EMNLP 2024, adds dual-space output distribution and hidden-state attention alignment between heterogeneous vocabularies. It demonstrates feasibility but adds teacher hidden-state/projector needs and optimization cost; does not immediately fit a sparse top-k-only cache. https://aclanthology.org/2024.emnlp-main.1010/
- **ALM (Approximate Likelihood Matching)**, Minixhofer et al. 2025, compares aligned byte-string *chunks* with tokenization-bias correction. Demonstrated tokenizer transfer down to bytes, and 8B-to-2B math distillation. In that latter experiment, avg GSM8K/MATH scores were **47.7 SFT, 47.1 DSKD, 48.2 MinED, 49.0 ALM+SFT and 44.6 pure ALM**. The small 1.3-point average improvement over SFT is real within that setup but **does not prove ALM pure-distill wins at 90M or in casual English**; indeed its pure objective lost to SFT there. https://arxiv.org/html/2503.20083v2 ; reference implementation https://github.com/bminixhofer/tokenkit .
- **Cross-Tokenizer Likelihood Scoring Algorithms**, Phan, Khisti & Ullrich, ICLR 2026, exploits BPE recursion to obtain **exact** scoring in a proper teacher-vocab-subset regime with O(1) teacher evaluations per student token; arbitrary vocab uses a general lossless procedure and practical approximation. Reported up to **12% memory reduction** and up to **4% task gain** on Qwen2.5-1.5B in studied settings, plus >2% GSM8K improvement in a general-regime trial. These are **their** outcomes, not Tensor64 head savings or expected KD gains. https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html ; https://arxiv.org/abs/2512.14954 ; https://github.com/truongbuu/cross-tokenizer-scoring .
- **CDM**, 2025, uses contextual mapping and shows alignment heuristics can matter as much as tokenizer overlap. Its experiments include Qwen2-0.5B but still greatly exceed 90M and are task-distribution-specific. https://arxiv.org/html/2502.11104v1 .

**Important implementation caveat for Tensor64:** a student vocabulary consisting of decoded Qwen token *strings* is not automatically eligible for the ICLR 2026 exact-subset algorithm. Verify subset **of the teacher BPE token IDs/merges**, compatible pre-tokenization, normalization, specials, prefix restrictions and actual scoring condition. The Qwen-mix design preserves Qwen's regex/NFC/byte encoder but selecting a subset and rebuilding BPE can change canonical segmentations. Gemma's SentencePiece route is **not** silently covered by a BPE-specific algorithm. Exact scoring may require additional teacher forward evaluations and cannot be recreated from a preexisting top-32 gold-prefix cache alone. ALM/DSKD likewise require more than plugging a mapping into P1.

**Overall transfer-loss answer:** the measured 9–19% boundary mismatch yields **no defensible numeric transfer-loss estimate**. Current defensible figure: `delta_BPB=unknown`, `delta_student_quality=unknown`, `P1_bias=unknown`, with an empirical alignment-frequency description only.

## 4. N64 cost ledger: conditional extrapolation, not a measured 16K deployment
REPO-REPORTED **MEASURED-PHYS** anchors: a particular 8K full-rank d=512 decoder at 439.815 ms/token; its 8K head GEMV is 34.416 ms from 4,194,304 MAC at 121.866 MMAC/s, while head logits/argmax contribute an estimated **2.5–3.8 ms** to the separate 16.76-ms epilogue. Minimum measured remaining RDRAM heap is 1,890,240 bytes in that configuration. Do not treat the 8 MiB installed RDRAM or a different workload's high-water as this same **free resident head budget**. Source: `2026-10-20_vocab_cost_n64_v1.md`.

REPO **ANALYTIC/SIM extrapolations** from those measured rates:
| Output head | 8K | 12K | 16K | Difference 16K vs *same head type* 8K |
|---|---|---|---|---|
| Full rank 512, resident | ~34.4 ms GEMV / ~2.11 MB INT4+scales | ~51.6 ms / ~3.17 MB | ~68.8 ms / ~4.23 MB | **+37.6 ms/token** incl estimated logit loop |
| Rank 128, resident | ~9.1 ms / ~0.56 MB | ~13.4 ms / ~0.83 MB | ~17.8 ms / ~1.09 MB | **+11.8 ms/token** incl estimated logit loop |

Note an easy-to-miss denominator mistake: **+11.8 ms is 16K rank128 against 8K rank128, NOT against the current 8K full-rank decoder**. Relative to current 8K full-rank, a 16K rank128 could actually be faster in this isolated analytic head model; the change requires a different runtime/input path and has **no measured Tensor64 quality or physical latency**. Rank128 compared with fullrank is not a controlled tokenizer experiment unless head architecture is included as a factor.

The 16K full-rank resident head adds **2,113,536 bytes**, exceeding this particular measured free heap by **223,296 bytes**. A smaller rank-128 output head potentially fits; a separate 16K input embedding may live in cart and pay input-row PI access, with cache/timing/Engram effects unproven. Streaming a full 4.23 MB head every token would cost ~287 ms at the repo's cited 14.76 MB/s PI planning rate before overhead; not a good trivial workaround. Avoid assuming prospective 19.46 MB/s fast PI timing is production-ready.

At the 439.815-ms measured base, a **fullrank** 16K analytic output-head extension yields ~477.4 ms/token; using the separate repo validation +10.1% BPT, **bytes/s ratio** is `1.101*(439.815/477.415) ~= 1.014`, only ~**1.4%** faster text delivery. At a 667-ms baseline the source reports ~4.2% bytes/s, not 10.1%. If using *common-excerpt* BPT ratio 4.280/3.975 ~=1.077, that same fullrank 440-ms calculation is actually ~**0.8% slower** bytes/s. These are scenario calculations; **neither proves the generated-text distribution or 16K quality**. For rank128 same-type comparison the source estimates ~7–9% 16K bytes/s gain over rank128 8K using its own validation BPT. Do not compare raw tok/s across vocabularies.

Deployment gate after a trained candidate exists: exact packed artifacts and sha256; ROM/cart bytes; head/input placement, peak RDRAM and fragmentation; stable physical token and byte wall times (cold/warm and distribution); PI/CPU/RSP overlap and correctness; generated-answer useful bytes per wall second; quality under the same decoder policy. **No gate is satisfied here for a new 16K model.**

## 5. Alternatives to a Qwen-mix 16K-only freeze
### A. Preserve current 8K, CE baseline and/or sequence-level KD
**Advantages:** zero tokenizer re-export, byte-complete existing tokenizer, shortest path to comparable C0 anchor, fewer output parameters and head rows, no need for teacher next-token distribution alignment when supervising teacher-generated text. **Costs:** longer sequences on this corpus; soft-label mapping errors if we use P1; potentially weaker performance per generated byte. A CE-only anchor is essential even if 16K wins.

### B. Build teacher-parametric 12K/16K after a non-Qwen teacher wins v3
**Advantages:** avoids optimizing the student for an arbitrarily selected Qwen tokenizer; may recover native-token exact projection and fewer mapping headaches, keeps one matched teacher comparison. **Costs:** makes tokenizer a *mediator/confounder* of teacher comparison. Teacher-specific vocabularies do not yield paired same-student teacher comparisons by default. A teacher-built 16K may be English/chat-weak on the common target mix or require BPE/SP adapter work. If Gemma wins, the repo's current Qwen-specific builder cannot simply be pointed at SentencePiece and assumed correct.

### C. Teacher-agnostic 12K or 16K byte-BPE selected on the *final student domain* 
**Advantages:** one tokenizer across teachers, stable cache/scorer and fairer teacher-effect estimate; optimize chat/short conversational turns, infrequent words, byte robustness, English usage and runtime constraints, rather than maximizing Qwen overlap. **Costs:** higher cross-tokenizer soft-label projection engineering or use of ALM/likelihood scoring; no measured quality yet. A 12K may be the sweet spot if rare-token counts, RDRAM placement or quality favor it.

### D. Byte-only 256-token student (separate architecture exploratory track)
From frozen common BPT ~3.975 and Qwen16 ~4.280, a naïve byte decoder needs roughly **4x** the number of autoregressive output steps per same ASCII English text, and every extra step repeats the whole decoder, not just a cheap head. UTF-8 multibyte characters, internal KV per step, continuation bytes and recurrent depth complicate the comparison. **Do not** present 256-way softmax speed as evidence for faster text throughput. BLT patches/MambaByte SSM or a hierarchical byte-patch output requires a new candidate architecture, scheduling model, training path and quality control. Keep as exploratory non-blocking research rather than an arm of the immediate 8/12/16K trial.

### E. Mixed vocab / decoupled input and output
Consider (i) a compact 8K/12K decoder output vocabulary with larger multi-gram input feature dictionary; (ii) input-only hashed Engram / byte n-gram expansion; (iii) teacher-vocabulary unions constrained to 16K; (iv) adaptive tail output if actual quality needs rare words. **Not** a naïve “one ID can mean different teacher tokens depending on teacher”: one student ID must have deterministic bytes and normalization, or CE and N64 decode correctness become undefined. A multilingual/cross-script union also reduces English capacity unless deliberately budgeted. Evaluate actual hash collisions, cart lookup, token/gather latency, and whether the extra input path beats allocating those parameters to body. The repo's 16K separate-input128 (A9) and tied128 (A3) are distinct factors; do not merge them under a generic “rank128”.

## 6. Decision table, with explicit triggers
| Option / decision | Expected value | Main cost or confound | Evidence today | Recommended disposition / flip criterion |
|---|---|---|---|---|
| **Freeze Qwen-derived 16K now** | Excellent Qwen string/subset compatibility; fewer decoder steps | Biases teacher comparison; 16K rank128 quality, cache adapter, input and N64 cost not validated | CPU boundary + BPT only | **NO** as unconditional freeze; **YES** as prospective 16K trial if output architecture passes |
| **Teacher-agnostic 16K after v3** | Single student tokenizer for fair multi-teacher studies and robust long-term teacher swaps | More sophisticated cross-tokenizer KD or hard-label-only route | Literature feasibility, no Tensor64 student proof | **Conditional preferred final candidate** if held-out paired BPB/quality and N64 bytes/s beat smaller vocab |
| **Teacher-parametric 16K of selected teacher** | May simplify soft labels and recover native teacher unit coverage | Must rebuild, retokenize, invalidate target caches; needs generic BPE/SP pipeline | Repo builder covers Qwen pattern only | **Challenger** after teacher selected; only promote on same teacher paired improvement |
| **Teacher-agnostic / selected-teacher 12K** | Save rows/heap and limit rare embeddings, moderate compression improvement | Loses some Qwen boundary compatibility and BPT | Repo 12K CPU data | **Primary fallback** when 16K quality gain < CI, cannot fit without bad head, or useful bytes/s worse |
| **Frozen 8K + hard/sequence KD** | Cheap stable control; zero soft-alignment requirement for text labels | More steps and potentially less soft transfer | CPU controls exist; not yet matched new trials | **Mandatory C0 anchor and fallback** |
| **8K Qwen-mix** | Native Qwen string mapping without doubling output head | Common BPT drops vs frozen 8K; changes normalization/special IDs | Repo CPU data | **Diagnostic challenger only**, not automatic replacement |
| **Byte-only output** | No fixed subwords, robust rare-byte coverage | ~4× autoregressive steps on sampled text; full decoder repeated | MambaByte/BLT are different architectures | **Defer to a separate architecture prereg**, do not block this freeze |
| **8/12K output + large n-gram input** | Decouple compression and input pattern capacity | Extra Engram/input complexity and cache/probe needs | Over-tokenization literature, no on-console trial | **Low-cost CPU/probe design challenger**, then independent training |
| **Multiple teacher-conditioned token IDs** | Would appear to maximize teacher overlap | Breaks deterministic student decode and fair shared space | Conceptual defect | **Reject** |

**Selection rule:** choose the best **feasible Pareto point** over held-out BPB, answer-level task quality, generated useful bytes/s and peak memory. Bound implementation effort and memory by exact pack limits. Require an **actual** paired quality gain with uncertainty, no unacceptable behavioral regressions and a hardware-feasible head before paying the 16K complexity tax. Do not decree “16K or else” based on 90% boundaries. If 12K and 16K overlap on quality confidence intervals and the 12K has lower cost/fragility, prefer 12K. If even 12K fails cost or quality, ship/further train 8K.

## 7. Cheap experiments that could overturn this recommendation
Do these **in sequence**, no GPU needed until the explicitly authorized separate training phase. CPU scripts/results, if ever written by implementers, must be in the task-specific scratch/external workspace until reviewed; this analysis wrote no scripts and accessed no private examples.

| Step | CPU-only test and comparisons | Metric / falsifier | Estimated effort class | Decision changed if... |
|---|---|---|---|---|
| **E0: implementation sanity** | Pure synthetic byte strings incl ASCII, punctuation, newline, partial UTF-8, numerals, repeated prefixes, NFC/NFD variants, EOS and chat turns; verify encode/decode, byte-offset alignment, BPE subset/merges condition and no zero-prob support assumptions for each 8/12/16K | Round trips; special ID semantics; teacher/student boundary flags; exact-subset eligibility | Minutes, no model | Failure blocks candidate; “teacher-exact” claim rejected if subset condition fails |
| **E1: balanced, blinded tokenization sweep** | Reproduce on content-frozen train/validation/test **without reading private data in this task**: frozen8, Qwen8/12/16, teacher-derived12/16 for top teacher(s), and neutral12/16; include short-turn/chat, English web, domain OOD and negative-control code/math/non-English; clean heldout IDs | Paired BPT and confidence intervals, bytes/token, 95th-pctl token length, embeddings singleton rates, frequency/Zipf tail, boundary/exact-occ both directions, tokenizer complexity | Minutes–hours CPU, tokenizer files only | Neutral 12K/16K dominates Qwen-mix on BPT/tail without introducing worse boundary or normalizer issues; change provenance strategy |
| **E2: stochastic lexical reliability** | On E1 frequencies compute token occurrence histogram, count rare/not-seen vocab rows; compare distribution on SFT vs pretrain vs heldout, prompt prefix and answer positions separately | Untrained/rare embedding share, train-to-eval shift, conditional distribution of split tail | Minutes CPU | 16K has many data-starved rows, or 12K offers same useful compression with much better embedding support |
| **E3: aligner synthetic oracle** | Fabricate a *known* byte-string probability distribution, two tokenizers deliberately disagreeing boundaries, enumerate all short completions; compare P1, exact BPE subset scoring, general recursion approximation and ALM-like chunk approximations | Ground-truth KL/BPB calibration and top-k truncation error by boundary status; correctness and runtime | Hours CPU, no teacher logits | An aligner has unacceptable bias on a small ground-truth fixture; do not run its KD arm |
| **E4: cache-support audit, after separate permission for cached scores** | Independently of boundary occurrence counts, on the same frozen contexts compare teacher top-k=16/32/64/128 projected support, tail bound, EOS and normalization; teacher prefix alignment and model-specific adapter failures | True retained *probability mass* and heldout surrogate NLL; uncertainty over omitted tail | Not runnable in THIS task (private cached logit data disallowed) | Soft-target scheme systematically loses important probability mass; prefer hard-label or different aligner |
| **E5: deterministic memory/time sheet** | Feed 8/12/16K geometry, rank128/fullrank and input placement to existing analytic workbook/Tick schema; distinguish measured throughput anchor from extrapolation | Peak allocation, storage/PI bytes, head MACs, projected useful bytes/s; headroom margin | Minutes–hours CPU | 16K rank128 can't fit margin or loses bytes/s at the intended decoder geometry |
| **E6: miniature training *only after prereg/admission*** | Same teacher, same train document bytes, same evals, heldout, seeds and compute cap; factorial at minimum 8K CE; 8K SeqKD; 12K SeqKD; 16K SeqKD; 16K P1 KD; then 16K ALM/likelihood if E3/E4 justified. Compare 16K separate-input128 vs tied128 separately, not conflated with vocab | BPB (paired document bootstrap), task correctness/IFEval, repetition, length, answer bytes/s and stable seed variance | **GPU phase, not executed or authorized by this report** | 12K/8K equals or betters 16K under quality and N64 constraints; recommendation flips |

**Value-of-information priority:** E0 + E1 + E3 first. E2 and E5 can run from E1 outputs and static geometry. Only seek new teacher logits/teacher GPU work when E3 proves the aligner warrants them. The E4 “next” criterion is an explicit permission boundary in this task: do not access private caches merely to make the report complete. No task here requires a downloadable model or inference payment.

### Minimal factorial to avoid a misleading “teacher winner”
Use a **shared fixed student tokenizer (frozen8) CE anchor for every teacher-selection study**. Compare multiple teachers on *one identical student tokenizer*, with identical content; independently compare **multiple student tokenizers using the same winning teacher**. Only after both axes are separately understood is a teacher×tokenizer interaction interpretable. A Qwen teacher paired with Qwen16 vs a Nemotron teacher paired with Nemotron16 conflates *two factors* and does not quantify teacher superiority. At least one same-tokenizer cross-teacher row is compulsory. Same base student architecture, numeric precision and supervision mix within each comparison; ranks 128/fullrank are separate head arms.

## 8. What must be frozen **before** any GPU trial
A signed pre-registration manifest with immutable identifiers, including:
1. **Inputs:** full document IDs and SHA256 for data splits; exact train/validation/test and decontamination policy including generated teacher text; partition locks before selection; domain weights (English/chat, negative-control tails); bytes and BPT denominators; NFC/UTF-8 policy.
2. **Student tokenizer:** exact `tokenizer.json` SHA256, source/selection algorithm and corpus digest, vocab size and ordered token-to-ID map, byte fallback, normalizer, pre-tokenizer regex, postprocessor/decoder, BOS/EOS/PAD/chat-turn stop IDs, strip policy; gold answer byte string fixture suite. A “16K” label is not sufficient.
3. **Teacher:** checkpoint *and revision* hash, base vs instruct, exact native tokenizer hash, chat/template policy, decoding params for SeqKD, stop tokens, top-k and temperature, teacher scoring context, source licenses; all teacher caches by immutable row hash and prefix/position hash, not only output filename.
4. **Transfer contract:** target construction and exact meaning of P1/ALM/recursion loss; teacher support/tail handling, fallback/hard-label coefficient, what positions are excluded, numeric precision and whether the algorithm does new teacher evaluations; cache provenance and regeneration policy.
5. **Student geometry:** exact body parameter count, total with vocabulary, head type/rank (A2/A3/A9 etc.), tied/untied input, weights/quantization geometry, Engram hash/token-ID interpretation, KV length, RDRAM/ROM packer, executor candidate. Include compute-budget policy so a larger head doesn't silently add parameters.
6. **Scorer:** same unaltered UTF-8 bytes and exact-once heldout references for BPB; reset/segmentation policy (existing Q16 draft: 256-token reset chunks, BOS=EOS 0, no EOS target) must be revisited for *byte-equal* cross-tokenizer score exposure and common-string likelihood validity. Use paired bootstrap at **document** level, not token-level independent errors; stable answer judging/IFEval prompts.
7. **Experimental controls:** seeds **1996/1997** reconciled from the conflicting head proposal (42/1337); optimizer/init, LR schedule, pretrain/CE/KD exposure measured in **original UTF-8 bytes and total compute** for cross-tokenizer fairness, plus positions inside each fixed-tokenizer arm; warmup, number of updates and stop policy; preregistered primary metric, minimum meaningful effect, confidence bands, OOD vetoes and decision rule. Within-tokenizer 64×131,072 labeled positions is a distinct budget from matched original bytes **and cannot masquerade as one**.
8. **Execution admission:** WRX lead approval and owner pause status (KD stage 2 and Nemotron smoke paused in cited repo note); a tokenizer review does not unpause them. Exact code revision, artifact paths, hardware owner, resume behavior, model admission, test outputs, package hash and physical validation requirement.
9. **Change control:** any alteration to tokens, IDs, normalizer, EOS, corpus, head geometry, target projection, scorer or training exposure **creates a new arm/version**; no mutation of the frozen tokenizer in place. If a new teacher wins, rebuild a *new* tokenizer candidate and rerun CPU gates, never graft into a live checkpoint.

### Migration dependency audit: teacher-parametric rebuild is not a harmless text config change
| Consumer | What changes and can break | Minimum revalidation |
|---|---|---|
| Embedding/head matrices and optimizer | Row identities reorder; shapes change with V; tied vs untied and rank structure change | New initialization or explicitly validated byte-string remap, shape/quant correctness, optimizer reset; old checkpoints **not** compatible by raw token ID |
| Engram hash table / n-gram addressing | Token IDs and token boundaries determine bigram/trigram keys, collisions, cache pointers and learned tables | Rebuild hashed addresses/stats, test collision distribution, re-train/recover Engram path |
| Labelled student data | All student sequences/position counts, prefix alignments, EOS and BOS may change | Full re-tokenization and data/source SHA tracking |
| Teacher P1 / soft caches | Same decoded bytes can be at different student positions; top-k IDs, conditional prefix and tail support changes | Reproject from retained teacher raw logits *if sufficient*, otherwise rescore; do not relabel old targets without proof |
| Trainer input/export | Repo notes Q16 root/select/export path not implemented in old 8K-only exporter | New Q16 exporter and exact-once heldout scoring tests, ensure no 8192 hardcode |
| Runtime ROM/cart and decoder | ByteLex, vocab IDs, softmax head rows, quant pack, lookup, EOS, tokenizer parity with host | Deterministic host-target fixtures, memory/cycle sheet, final physical console gate |
| Quality/eval historical comparisons | Token-level perplexities, context window bytes, examples/step and generated tok/s noncomparable | Re-score unchanged original strings as BPB, answer accuracy and useful bytes/s, paired seeded trials |

**Recommended rollback:** do not remove frozen 8K files or historical experiments. Carry forward only provenance-resolved source bytes and experiment manifests, not token IDs or embedding rows without explicit remapping verification.

## 9. Claim-to-source evidence matrix (required audit)
The “applies here?” field states transferability to **~90M/d=512/N64/student-distillation** rather than whether the paper is valid. Repo URLs are review locators to already inspected tracked notes, not external verification of historical raw experiments.

| Claim | Source URL | Scale | Applies here? | Confidence |
|---|---|---|---|---|
| Vocab optimum depends on model FLOPs, data and width; 33M–1.13B studied; 3B validated | https://arxiv.org/html/2407.13623v3 | 33M–3B, pretraining | **Partially**; inference+lowrank N64 cost differs | **High** for trend; **low** for numeric 16K optimum |
| Data-scarce 302M may shift optimum 16K→10K | https://arxiv.org/html/2407.13623v3 | 302M example | **Partially**; warning about small-data rare rows | **Moderate** |
| Larger input n-gram vocabulary can help without an equally large output | https://proceedings.mlr.press/v267/huang25bb.html | ICML 2025 model family | **Conceptual**, requires input-path probe | **Moderate** |
| Compression is not a reliable sole tokenizer quality metric | https://aclanthology.org/2025.acl-long.1546/ | English/multilingual tokenizer/model sweep | **Yes**, motivates BPB and task trials | **High** |
| Larger vocab can help general LMs | https://aclanthology.org/2025.findings-acl.57/ | General LM study | **Partially**; no 90M head proof | **Moderate** |
| Zipf distribution helps diagnose lexical support | https://aclanthology.org/2025.emnlp-main.1421/ | NLP + other domains | **Partially**, intrinsic screening only | **Moderate** |
| Byte-level Mamba architecture viable, but sequences longer; special decoding used | https://arxiv.org/abs/2401.13660 | MambaByte research models | **Only separate architecture**, not drop-in | **High** for paper; **low** for N64 fitness |
| Entropy-based dynamic byte patches can compete at large scale | https://aclanthology.org/2025.acl-long.453/ | Up to 8B / 4T bytes | **Only separate architecture** | **High** for paper; **low** for 90M extrapolation |
| ULD supports cross-vocab KD via transport | https://arxiv.org/abs/2402.12030 | LLM distillation | **Method candidate**, not current top-k implementation | **High** feasibility; **low** expected gain |
| DSKD dual representations/output spaces transfer across vocabularies | https://aclanthology.org/2024.emnlp-main.1010/ | Large teacher/student | **Method candidate**, hidden states required | **High** feasibility; **low** 90M expected gain |
| MinED uses lexical/edit alignment and has known semantic ambiguities | https://arxiv.org/html/2502.11104v1 | Cross-tokenizer LM trials | **Screen baseline**, heuristic error | **Moderate–high** |
| ALM works across subword/byte, 8B→2B math KD; mixed vs pure objective differs | https://arxiv.org/html/2503.20083v2 | 2B–8B math/IT | **Candidate**; no Tensor64 loss bounds | **High** reported; **low** 90M predictive value |
| Exact subset BPE likelihood and general BPE recursion are possible | https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html | ICLR 2026, Qwen2.5 1.5B, GSM8K | **Potentially**, only after proving BPE assumptions | **High** theory scope; **low** simple P1 equivalence |
| Repo: frozen8/Qwen16 boundaries 81.6/90.8% vs Qwen | file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md | 1,920 excerpts, CPU, Qwen-biased 16K | **Yes** as an engineering metric, **not** transfer loss | **High** for note, external re-run not done |
| Repo: later LFM/OLMo/Ling tokenizers measured; LFM and OLMo no longer missing/proxy | file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-24_teacher_selection_v3_tokenizer_n64_axes_v1.md | CPU same excerpts | **Yes** to avoid false disqualification | **High** for read note |
| Repo: Qwen16 7.14% fewer common tokens; 12K plausible | file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-23_tokenizer_design_packet_v1.md | CPU text sampled web/chat/common | **Yes** for length, **not** quality | **High** for note, domain-limited |
| Repo: 16K dense +37.6ms and +223KB beyond measured headroom, lowrank +11.8ms *vs lowrank8* | file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-20_vocab_cost_n64_v1.md | Physical 8K baseline + analytical 12/16K | **Yes** for sizing/planning, not full-model prediction | **High** baseline; **moderate** extrapolation |
| Repo: Q16 scorer/exporter incomplete; head rank128 quality untrained | file:///Volumes/NVM/AI%20Coding%20Projects/Tensor64/docs/research_notes/2026-10-24_q16_head16k_prereg_review_v1.md | CPU audit + proposals | **Yes**, a freeze dependency | **High** for note |
| A 9–19% boundary mismatch has no universal fixed delta in KL/BPB | https://arxiv.org/html/2503.20083v2 | Mathematical information/conditioning argument | **Yes**, rejects causal extrapolation | **High** mathematical; numeric transfer effect still unknown |
| 16K tied head is 8,388,608 parameters = 9.32% of 90M | Derived: `16384 * 512 / 90000000` | d512 nominal 90M | **Yes under stated tying/total assumptions** | **Exact arithmetic** |

## 10. Handoff to t64-codesign and t64-training
1. **t64-codesign:** replace “Qwen16 preferred because 90.8% boundaries” in any draft with a provisional architecture/two-factor design. Preserve CPU compatibility table, explicitly identify its Qwen-derived construction bias, mark LFM/OLMo amendment current, add teacher-independent 12K/16K challenger and 8K CE anchor. Keep head proposals A9 (separate input128) and A3 (tied128) distinct. Record physical 8K head measurements vs projected 16K.
2. **t64-training:** freeze the independent axes: teacher selection on byte-level scoring and teacher quality first; student vocab comparison on the *same* chosen teacher second. Take E0/E1/E3 CPU receipts; choose finite arm set and freeze manifests, common scorer and seeds; no old 8K exporter reused for Q16. Preserve the owner pause on actual KD training until separately lifted by the owner.
3. **Teacher-switch contract:** if non-Qwen wins, candidate-build 12K and 16K from **that teacher's tokenizer semantics** (or use neutral vocabulary), rerun CPU compatibility and normalization tests, then create new caches and new checkpoint IDs. No shared raw student-token-ID assumptions with previous Qwen runs.
4. **Promotion question:** Does 16K improve *held-out BPB and answer quality per useful wall second*, with a feasible tested head, versus 12K and 8K? If the answer is not demonstrably yes, keep 12K or 8K. Neither boundary alignment alone nor a teacher's public leaderboard score resolves it.

## Scope and unverified questions
No model checkpoint was trained, no teacher logits were scored, no hidden states inspected, no private reference datasets read, no samples downloaded, no N64 probe performed, no GPU/WRX operations executed. The exact form of the proposed neutral/teacher-parametric vocabularies and their downstream quality, relative transfer loss, teacher top-k retained probability mass, rank128 quality penalty, actual 16K runtime and Engram interaction all remain **UNKNOWN**. “16K target” retains the owner's architectural allowance, not the status of a frozen training decision. This report deliberately identifies tests that can falsify its preferred direction.

STATUS: DONE
