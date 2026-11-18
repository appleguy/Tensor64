# Cross-tokenizer probability mapping at 4K–8K — finalized partial evidence

**Status:** research closed for this pass; partial measured result. A verified Nemotron top-32 cache is available; Qwen3.6, Ling, and Mellum caches remain missing. Do not generalize the Nemotron result to those teachers or call this a completed four-teacher bakeoff.

## Existing `span_rows` baseline

Source: [`SMALL_VOCAB_V1.md`](SMALL_VOCAB_V1.md) and [`SMALL_VOCAB_V1.json`](SMALL_VOCAB_V1.json), 5,000-answer chat1m sample, existing `build_records.py` byte-span rule. Soft = share of student positions with a target; short = teacher token starts at the student position but ends before the student token; inside = student position begins inside a longer teacher token. Values below are percentages, JSON values rounded here to 0.1 pp.

| Student vocab | Teacher | Soft target share | Short teacher | Inside teacher token |
|---:|---|---:|---:|---:|
| 4K | Nemotron | 78.0 | 0.5 | 21.5 |
| 4K | Qwen3.6 | 77.0 | 0.4 | 22.6 |
| 4K | Ling | 76.8 | 0.4 | 22.8 |
| 4K | Mellum | 74.3 | 2.9 | 22.8 |
| 6K | Nemotron | 84.2 | 0.5 | 15.3 |
| 6K | Qwen3.6 | 83.1 | 0.5 | 16.4 |
| 6K | Ling | 82.9 | 0.4 | 16.6 |
| 6K | Mellum | 80.2 | 3.2 | 16.6 |
| 8K | Nemotron | 88.0 | 0.7 | 11.4 |
| 8K | Qwen3.6 | 87.0 | 0.6 | 12.5 |
| 8K | Ling | 86.8 | 0.5 | 12.7 |
| 8K | Mellum | 83.8 | 3.4 | 12.7 |

The lost positions are overwhelmingly inside longer teacher tokens, not alignment failures. Mellum also has a larger short-teacher fraction. Existing output covers 5K chat answers and panel391; it is tokenizer-boundary coverage, **not** post-filter probability mass, entropy, or model-quality evidence.

## Candidate methods and fit to this data path

**Sparse-cache caveat:** ACL 2025 Sparse Logit Sampling finds naive cached top-K probabilities biased and tail-incomplete; transferred-top-32 mass here measures only listed mass retained by a map, not calibrated full-distribution fidelity (S044).


| Rule/method | What the method maps | Prefix-of-teacher behavior | Can existing one-row teacher top-32 support it exactly? | Current status |
|---|---|---|---|---|
| `span_rows` (control) | Teacher tokens aligned by byte starts/ends to student spans; maps candidate teacher tokens to student targets | No target at a student start inside a longer teacher token; hard-target only there | Yes for the current row-level operation, modulo top-32 truncation/candidate filtering | Measured baseline above |
| Candidate byte-prefix / top-k route | Aggregate listed teacher-token probability by compatible student-token byte prefix at an aligned position, retaining unmatched mass as residual | Can route listed mass for candidate bytes sharing that prefix; cannot produce the conditional distribution after consuming a prefix | Yes for observed candidates at that aligned row; not exact over omitted teacher tail or later student positions | Implemented in `xkd_mapping.py`, unit-tested; Nemotron measurements below |
| DVLM | Re-tokenizes student tokens as teacher-token groups and learns a student-vocabulary head over frozen teacher backbone | Explicit hybrid-prefix attention represents token groups/prefixes and emits one student-vocab distribution | No; requires teacher model/head training and context, not sparse cached rows | 2026 preprint; strong larger-vocabulary-mismatch alternative only if teacher scoring/training becomes available (S042) |
| CDM | Contextual dynamic sequence alignment plus context-aware top-k vocabulary candidates, learned from model outputs | Contextual span alignment improves token correspondence but does not give exact probability for a student byte-prefix continuation | No; requires contextual teacher/student logits and alignment | ACL Findings 2025; not a static row mapper (S040) |
| MultiLevelOT | Joint token-level and sequence-level Sinkhorn/optimal transport | Sequence coupling handles many-to-many token spans; not an exact prefix conditional | No; requires teacher/student sequence logits and a coupling | AAAI-25; not a static row mapper (S041) |
| MinED | Minimum-edit-distance mapping between individual vocabulary tokens, followed by logit projection/alignment | Similar-text token mapping is not exact prefix continuation probability; separate sequence-DP methods align token sequences | No; not a top-k byte-span remapper | Research comparator only; do not conflate token-level MinED with sequence-DP alignment |
| ULD | Optimal-transport matching between token distributions | Similarity transport handles non-identical tokens; not a byte-prefix conditional probability | No; requires distributions and token cost matrix | Research comparator only |
| DSKD | Learned cross-model projectors/attention and exact-token alignment | Sequence-level learned alignment; not a static cache transformation | No; needs model hidden states/logits and training | Research comparator only |
| ALM | Match approximate likelihoods of shared text continuations | Scores continuations regardless of token boundaries | No; requires teacher/student continuation likelihoods | Strong pure-KD research candidate; not a top-32 remapper |
| BPM | Route on-policy teacher probability through byte-prefix-compatible student paths with residual | Explicitly follows student byte prefixes, including student prefixes within teacher-token byte strings | No; requires teacher scoring on student rollouts/prefixes | Strong prefix-aware research candidate; online/on-policy, not this fixed cache |
| CSD | Match distributions over common sequence events plus a residual mass event | For multi-token mismatches, fixes observed prefix and scores final-token alternatives by chain-rule conditionals | No; missing conditionals on alternative prefixes cannot be recovered from one top-32 row | Primary paper reports top-16/128 ablations on Qwen/Phi-to-Llama/Gemma (S050,S081); not Tensor64 teacher/vocab measurements |
| ESCD | Aggregate teacher mass over prefix-compatible events; supervise summed student probability over byte-valid next-token completion set at visited child | Explicit residual-byte completion after a student token is a strict prefix of a teacher token; does not prescribe a distribution among valid child tokens | No; teacher top-k may supply root mass, but student probabilities at visited child states are required; no per-token target entropy is defined for the completion set | 2026 preprint; code forthcoming; complementary event-set loss, not a static-cache mapper (S055-S056) |
| SimCT | Match short multi-token continuations jointly realizable by both tokenizers | Adds supervision beyond shared tokens, including prefix-related multi-token events | No; needs teacher/student continuation probabilities on rollout histories | 2026 preprint; online continuation scoring, not a static top-k transform |
| O²PD | Reliability-gated on-policy divergence and support strategies | Addresses reliability of teacher advice on student prefixes, not byte-prefix mapping | No; requires rollouts and full teacher/student support diagnostics | Adjacent reliability method; not a direct candidate mapping |
| E-SCOT | Sparse span-constrained optimal transport with entropy-adaptive weights | Character-span support aligns mismatched/multi-token spans but does not provide interior-prefix teacher conditionals | No; requires contextual teacher/student distributions and a transport plan, not one sparse row | ICML 2026 primary paper confirms low-overlap approach; not cache-only (S046) |
| SeDi | Bipartite semantic alignment, sliding-window re-encoding, and student-entropy matching | Re-encoding addresses vocab/segmentation mismatch but needs fresh teacher/student logits | No; requires model scoring and training | AAAI 2026; not a static row mapper |
| DWA-KD | Bidirectional representation projections, entropy weights, and Soft-DTW sequence alignment | Aligns full sequences; does not infer conditional mass for each interior byte prefix | No; needs teacher/student representations and training | EACL 2026; not a cache-only alternative |
| ACTD | Vocabulary/sequence alignment with anchor loss and residual regularization; includes multi-teacher objective | Abstract does not specify explicit byte-prefix conditional target | No; aligned model predictions and optimization required | EMNLP 2026 abstract reports multi-teacher results; no static top-k mapping evidence (S080) |
| CTPD | Character-span aligned preference supervision with TIS-DPO | Aligns spans for preference credit, not next-token conditionals within teacher tokens | No; requires preference pairs and model optimization | AAAI 2026 adjacent method, not a logits-row mapper |
| BLD | Shared byte prediction interface with student byte decoder | Byte conditionals represent interior prefixes, but teacher byte probabilities are approximate and require full model scoring; added student byte head is trained then removed | No; requires teacher scoring and a trainable byte head, not sparse cached top-32 | 2026 primary paper reports mixed results and no uniform dominance (S047) |
| X-Token (P-KL/H-KL) | Sparse student-to-teacher lexical projection plus chunk-level chain-rule distribution merge | Student token is re-tokenized as teacher-token sequence and weighted; aligned chunks cover multi-token spans but do not estimate exact interior-prefix conditionals | No; requires teacher/student sequence logits and projection | Strong full-logit upstream method; paper reports pair-specific P-KL vs H-KL preference, so no universal mode (S043,S045) |
| Byte-logit EOT / Marginalize-It | Converts full teacher token logits to a 256-byte student distribution (exact EOT or approximate marginalization) | Byte sequence explicitly represents interior prefixes; no direct target for our fixed 4K/6K/8K tokenizers | No; top-32 omits required teacher support, and output vocabulary differs | Adjacent small-vocab alternative only if adopting a byte student and retaining full teacher scores (S058-S059) |
| DPCA | Dual-pointer aligns decoded teacher/student sequences into minimal synchronized chunks; redistributes chunk log-likelihood credit using student priors | Chunk alignment handles tokenizer prefixes/multi-token mismatches at rollout time; does not give a static exact interior-prefix next-token target | No; needs current student/teacher rollout probabilities | Primary paper uses semantic-prior-proportional chunk credit; checked repo HEAD 927a8264 instead uniformly averages teacher chunk logp over student tokens (paper/code discrepancy). Open user issue reports PPO tensor-shape mismatch. Rollout/model-score dependent; not a static row mapper (S060,S062-S065) |
| GOLD / ULD hybrid | Rendered-text span alignment; exact common-token KL and sorted ULD over uncommon vocab tails | Aligns model-scored visible spans; does not recover conditionals from an isolated top-32 row | No; requires teacher/student logits and span alignment | Official TRL experimental implementation; separate from X-Token projection (S024-S029,S045) |
| Recursive BPE likelihood scoring (ICLR 2026) | Reconstruct cross-vocabulary sequence likelihood/probabilities from BPE recursive structure | Supports exact-subset or arbitrary-vocab continuation scoring (lossless/approximate paths) | No; requires recursive model evaluation, not only native top-32 | Relevant for a future rescoring pipeline; official repo is an early 2-commit prototype (S074,S079) |
| E-SCOT (ICML 2026) | Sparse span-anchored OT with vocabulary-agnostic ground metric and entropy reweighting | Span locality addresses alignment but abstract does not define explicit interior-prefix conditional target | No; contextual aligned transport needs both model distributions | Candidate for low-overlap training, not an offline top-32 mapper (S075) |
| X-Token | Sparse tokenizer-string projection and P-KL/H-KL losses | String-rule projection allows related strings; does not establish conserved byte-prefix target mass | No; checked NeMo guide projects student logits into teacher space and consumes full teacher logits | Model-side, CUDA-IPC implementation; reverse direction from cached teacher→student mapping (S076,S078) |
| ESCD | Event-set completion objective over compatible student next-token children | Explicitly supervises summed probability for byte-valid completions after a student prefix | No; requires on-policy student states/predictions and teacher events | Prefix-aware but not tokenwise categorical soft targets; code forthcoming (S077) |

## Interim recommendation (not a final bakeoff verdict)

Keep `span_rows` unchanged at 4K/6K/8K. The Nemotron top-32 comparison shows the byte-prefix candidate materially increases soft-target coverage, but it also transfers less probability mass and no quality/training comparison is permitted or available. New OPD evidence (not Tensor64's offline objective) further cautions that improved structural coverage can hurt downstream quality when supervision is unreliable. Therefore the requested `build_records.py` recommendation is: adopt no new mapping at any vocab size on current evidence; keep `span_rows` until reliable per-teacher measurements and an authorized quality study support a change. The listed top-32 cannot recover omitted probability or exact conditional probabilities after the student consumes an interior prefix. The per-teacher mapping comparison is explicitly deferred until real Qwen3.6, Ling, and Mellum top-32 caches exist; SMALL_VOCAB boundary-coverage numbers are not substitutes. For baseline density alone 8K is best, 6K intermediate, 4K loses about 10 pp versus 8K; student quality and training cost/benefit are not evaluated here.

Per-teacher impact is real but modest among Nemotron/Qwen3.6/Ling (within 1.2 pp at each size); Mellum trails Ling by 2.5/2.8/3.0 pp at 4K/6K/8K and Nemotron by 3.7/4.1/4.1 pp. The existing teacher-closure tokenizers in `SMALL_VOCAB_V1.md` do not improve their own teacher's soft share over the mixed tokenizer at the same size, so retain the mixed tokenizer provisionally. That is a `span_rows` density result only, not evidence for alternative rules.

## Missing measurements before final recommendation

- Correct W680/T52 top-32 files for Qwen3.6, Ling, and Mellum with per-teacher identity/tokenizer and aligned row provenance (only Nemotron found).
- Alternative rule module(s) beside `span_rows`, unchanged baseline code, and narrow CPU tests.
- Per-teacher 4K/6K/8K target entropy and transferred mass, with top-32 omitted tail reported separately.
- Repeated source/saturation review and recommendation revision based on those results.

Research source list: [`REFERENCES.md`](REFERENCES.md). Progress/data audit: [`XKD_CURSOR.md`](XKD_CURSOR.md).

## Direct cached-top-32 measurement (Nemotron only)

Input: `/Volumes/NVM/Tensor64-Private/working/nemo-teacher-gen/items.jsonl` (23,072 rows; 1,866,025,529 bytes; SHA-256 `28756904e173f901781ee9f02318fce5fee49f1c6147723d6af5b48e3608d89b`). This local file was verified byte-identical to `C:\w680\t52\nemo_gen\items.jsonl`. It stores each chosen teacher token's top-32 native-tokenizer candidates and log-probabilities. Of the rows, 19,679 end with EOS and reconstruct exactly; 3,393 were skipped (3,231 `finish=limit` incomplete rows, remainder malformed/unmappable). CPU script: `measure_xkd_top32.py`; it streams the file once, uses the exact SMALL_VOCAB_V1 student tokenizer JSONs, and leaves `span_rows` untouched. Baseline reproduces `build_records.clean_map` markdown/whitespace handling, candidate first-student-token mapping, and production defaults `--min-mass 0.5` and `--keep 24`; the cleaner was compared directly against production on synthetic cases. Prefix rows require a full exact segmentation of the chosen teacher-token clean span. Share is weighted by answer token positions plus EOS boundary; entropy (nats) and transferred mass are computed over stored top-24 mapped candidates. This is answer-span measurement, not a claim about which rows survive production full chat-window/supply filters or downstream quality. Mean teacher top-32 mass is separately listed.

| Student vocab | Rule | Soft target share | Entropy (nats) | Transferred teacher mass | Mean listed top-32 mass |
|---:|---|---:|---:|---:|---:|
| 4K | span_rows control | 71.45% | 0.5307 | 99.37% | 99.38% |
| 4K | byte-prefix candidate | 85.80% | 0.4379 | 97.03% | 99.38% |
| 6K | span_rows control | 76.96% | 0.5349 | 99.36% | 99.38% |
| 6K | byte-prefix candidate | 86.79% | 0.4685 | 97.68% | 99.38% |
| 8K | span_rows control | 80.50% | 0.5372 | 99.35% | 99.38% |
| 8K | byte-prefix candidate | 87.50% | 0.4874 | 98.10% | 99.38% |

On this Nemotron cache, the prefix candidate gives +14.34/+9.84/+6.99 percentage points of soft positions at 4K/6K/8K, but its mean transferred mass is lower by 2.34/1.68/1.25 points versus the span_rows control. Those are different tradeoffs, not a quality win: prefix targets at interior positions condition on the observed chosen teacher-token segmentation, are not independent next-token logits, and do not recover omitted top-32 tail or exact continuation conditionals. Across vocabularies, the gain shrinks as the student vocabulary grows. For the fixed cached-training path, retain `span_rows` pending evaluation on the other three teacher caches and downstream training; consider the prefix rule only if a deliberate conditional/on-policy objective is acceptable. Current per-teacher tokenizer effect conclusion remains the separate SMALL_VOCAB_V1 boundary-density result, not this mapping bakeoff.

## Closure-tokenizer profiler diagnostic (not adoption evidence)

A bounded CPU smoke pass (`XKD_NEMO_CLOSURES_SMOKE_14.json`) processed 14 complete Nemotron-cache records across the mixed and per-teacher-closure 4K/8K tokenizers (14 additional rows were skipped). This is too small and teacher-specific to support a production decision; it only verifies the closure measurement path and supplies a preliminary debugging signal. No closure 6K tokenizers are in the current set.

| Student tokenizer | Size | span_rows soft share | Prefix soft share | Prefix entropy (nats) | Prefix listed mass transferred |
|---|---:|---:|---:|---:|---:|
| Nemotron3.5 closure | 4K | 67.06% | 87.45% | 0.185 | 98.30% |
| Nemotron3.5 closure | 8K | 73.42% | 88.30% | 0.204 | 98.66% |
| Qwen3.6 closure | 4K | 64.15% | 86.12% | 0.195 | 98.00% |
| Qwen3.6 closure | 8K | 70.28% | 86.28% | 0.222 | 98.41% |
| Ling3.0 closure | 4K | 63.67% | 86.18% | 0.194 | 97.87% |
| Ling3.0 closure | 8K | 69.81% | 86.46% | 0.215 | 98.29% |
| Mellum2 closure | 4K | 61.49% | 85.66% | 0.189 | 97.82% |
| Mellum2 closure | 8K | 66.99% | 86.25% | 0.207 | 98.22% |

Every row above uses Nemotron teacher top-32 data, not a teacher-matched closure cache. The 14-record subset shifts the mixed 4K/8K shares materially from the full-cache figures, confirming that it must not be generalized. Full four-teacher measurements remain unfulfilled.

## Same-slot mass audit: bounded retained Nemotron sample (2026-11-18)

Run `measure_xkd_top32.py --mass-partition --limit 64` in the runtime
Python to replay the first 64 jointly accepted records for all three
tokenizers. The optional audit hashes the exact input prefix consumed
and the tokenizer files; it leaves the production target rule unchanged.
The scanned prefix SHA-256 is
`dd78e7c64d8bf4227a7cf962cc6ca0badf597693ecd9962766edd08e858017d4`.

| Vocab | Student slots | Shared, both rules | Baseline only | Prefix-only interior | Shared retained | Interior retained | Interior listed-unrouted | Interior omitted top-32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | 1,971 | 1,500 | 8 | 186 | 97.59% | 79.59% | 19.44% | 0.97% |
| 6K | 1,807 | 1,498 | 8 | 112 | 97.54% | 81.01% | 18.03% | 0.96% |
| 8K | 1,704 | 1,498 | 6 | 66 | 97.51% | 81.18% | 17.79% | 1.03% |

The rules agree on mass at shared slots. No prefix-only boundary slots or
interior `--keep` pruning were observed. Interior gains are new slots,
not improved mass on existing slots. Most missing mass there is **listed
teacher candidates excluded by the routing rule**, not teacher top-32
omission. At an interior position, candidates incompatible with the
observed prefix are not outcomes on the student's conditional next-token
support. Do **not** assign `1 - retained` to student REST. A proper REST
event needs teacher probabilities on the same conditional event space,
including disjoint named outcomes and their complement.

Selection warning: 420 of 484 records were skipped (371 hit inconsistent
cached mass, 47 lacked final EOT, two failed UTF-8 reconstruction). A
separate scan of the 60,156 32-distinct-candidate rows in those 484 records
found 18,243 sums above 1 by more than 1e-6, median excess 1.56e-5,
maximum excess 5.04e-5, none above 1e-4. This documents small overshoots,
not their cause. No silent correction was applied. The accepted
sample is small and filtered; the table cannot estimate corpus-wide
coverage or trained quality. Before using this cache for mass-calibrated
KD, validate log-probability precision at the source and rerun with a
specified normalization/tolerance sensitivity check; separately qualify
the conditional event map on a matched teacher and student trajectory.

### Fixed-prefix sensitivity to cache serialization

The checked-in producer `kd_engine_v1/nemotron_gen_cache.py` rounds each
candidate log-probability to four decimals. It computes the tail from the
server values *before* logp rounding, then rounds that scalar to five
decimals. This source explains the scale of the overshoots; it is not
a claim that the original server logits are available. The optional
audit intersects the logp-rounding total-mass envelope with the
tail-rounding envelope and [0,1]. It chooses a compatible total and
scales all listed weights by the same factor. Incompatible rows are
rejected, never silently clipped into valid training targets.

Replay strict and sensitivity modes on the identical 484-line input
prefix using `--mass-partition --scan-limit 484`, with
`--rounded-mass-sensitivity` added only for the second run. Both receipts
have the same scanned-prefix and tokenizer hashes. Strict accepted
64 records; sensitivity accepted **430**, with 47 missing EOS, two
UTF-8 reconstruction failures and five records outside the rounding
envelope. The samples differ in acceptance; do not attribute the
difference in their average retained mass to rescaling alone.

| Vocab | Shared slots | Baseline only | Prefix-only interior | Interior retained | Interior listed-unrouted | Interior omitted top-32 |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 38,587 | 670 | 8,672 | 85.75% | 14.04% | 0.21% |
| 6K | 38,457 | 691 | 5,869 | 85.54% | 14.26% | 0.20% |
| 8K | 38,386 | 703 | 4,236 | 85.79% | 14.01% | 0.20% |

The conclusion survives the sensitivity check: both rules agree on
shared slots, and the gap at new interior slots is mostly listed
mass excluded by routing, **not** omitted top-32 mass. Do not turn it
into student REST. This is bounded offline analysis, not recovered
logits or authorization to use these targets in a trainer. For a
new calibrated cache, retain full API precision, verify closure per
row, and qualify the conditional event map separately.
