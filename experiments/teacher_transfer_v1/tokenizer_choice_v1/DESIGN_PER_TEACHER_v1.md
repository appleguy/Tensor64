# DESIGN_PER_TEACHER_v1: ranked per-teacher student-tokenizer and cross-tokenizer KD design

Owner: t64-tok-sonnet (skeleton 2026-11-10); t-tok-research fills it in place, one pass at a time. ABI: normalised ASCII input, student-native control IDs (owner answer 2026-11-10). Every Tokenizer Lab teacher stays open; E2/E3 stay generic over teachers. Evidence grades: P=peer-reviewed, R=preprint, B=blog/issue/repo, L=local measurement.

## Fixed per-teacher template (copy for each teacher)
### <Teacher> (native head size, tokenizer family, thinking switch, local tokenizer path or "not staged")
1. **Student tokenizer candidates (ranked):** construction, vocab size, why, source (grade).
2. **KD method (ranked):** method, teacher passes per student position, exactness, source (grade).
3. **Offline cache format:** fields, bytes per native token / per span.
4. **E2a numbers (local, E2A_ALIGN.md):** N_T/N_S, span shape per student candidate.
5. **Risks / what would change the ranking.**
6. **Open measurement (E2b/E3).**

## Teachers (all open)
- Nemotron 3.5 Lightning (131,072)
- Qwen3.6-35B-A3B (248,320)
- Ling-3.0-tiny (157,184)
- Mellum2-12B-A2.5B-Instruct (98,304; tokenizer not on local disk)
- Gemma 4 26B-A4B (262,144; tokenizer not on local disk)
- Xing4.0-29B-A4B (131,072; tokenizer not on local disk)
- LFM2.5-8B-A1B post-trained (reasoning-only; thinking-token measurement pending in t-lfm-think-len), Granite 4.1 (tokenizer only) as extra rows where evidence exists

## Cross-teacher findings (fill from research passes)
- Methods table: ALM/tokenkit, Phan et al. ICLR 2026 compatible-BPE likelihood, BPM, byte-level marginalization, ULD/MinED, X-Token/CSD, newer 2026 preprints.
- Student construction: SuperBPE, boundless/length-limited BPE, independent BPE 4K-16K, teacher-merge-prefix subsets, others.
- Decision aid baseline: /Volumes/NVM/AI_Agent_Runtime/web-runs/t64-tok-decision-aid-20261110/reply.md.

## Pass log (newest first; one line per pass: pass number, new sources opened, what changed)

## Seat-contributed evidence (t64-tok-sonnet, 2026-11-10; research lane may restructure)
- Methods fit (arXiv abstracts read directly): Cross-Tokenizer Likelihood Scoring 2512.14954 (exact when student vocab is a subset of the teacher's, O(1) evals/token; lossless general case); CSD 2610.28895 (common-support + residual event, chain-rule virtual support; 1B-scale evidence); BLD 2604.07466 (byte-level decoder head on student; needs head change, inconsistent gains). Details: SONNET_READING_NOTES.md.
- Local E2a (E2A_ALIGN.md, all 8 teachers x p1-16K/BPE-12K/SuperBPE-16K): spans byte-equal, p95 1-2 tokens/side, max <16; N_T/N_S 0.86-0.95 (p1, BPE-12K) vs ~1.0-1.05 (SuperBPE); cache ~31-35 MB per 1M student tokens. Alignment is not the discriminator across teachers; cost and student quality are.
- Control (tokenizer_control_v1/results/NOTE.md): p1 16K beats independent 12K refit by +0.021..+0.027 BPB (main arm, 2 seeds); CE forks disagree by seed. Evidence only, no freeze (owner). Favours teacher-derived/prefix-structured students over independent small refits.
- Open gate: SuperBPE N64 encode cost (b-7bk.10).

### Cross-teacher design update (Pass 4)
Evidence grades: P=peer-reviewed, R=preprint, B=repo, L=local measurement.

- **All six teachers (Nemotron 131,072; Qwen 248,320; Ling 157,184; Mellum 98,304; Gemma 262,144; Xing 131,072):** Keep a matched 4K/8K/16K comparison open. Current practical candidate order is (a) byte-fallback BPE prefix/subset only when source tokenizer normalization, byte alphabet and special-token treatment are byte-identical; (b) teacher-conditioned student BPE trained to output corpus for efficiency, scored with ALM/ULD; (c) independent BPE/SuperBPE as compression arms, not presumptive winners. No independent evidence selects a winner by teacher or output genre at <=100M. The NeurIPS vocab scaling study finds vocabulary/model size interact; it does not establish optimal N64 vocab. The 2026 objective/search study reports bottom-up procedures generally better BPB than top-down, but no consistent BLiMP ranking (P). [Scaling laws](https://proceedings.neurips.cc/paper_files/paper/2024/hash/cf5a019ae9c11b4be88213ce3f85d85c-Abstract-Conference.html); [Objective vs Search](https://aclanthology.org/2026.emnlp-main.2307/).
- **KD choice:** For a true merge-prefix student of a teacher's BPE, recursive event decomposition gives exact likelihood scoring in principle; this is not equivalent to simply slicing native logits, and byte fallback does not by itself guarantee identical normalization or control tokens. Cache teacher token logprobs plus byte-span boundaries/recursive decomposition; do not cache only top-k if exactness required. For arbitrary student segmentation use ALM/ULD approximate alignment, or experimental BPM/byte-head. BLD explicitly changes student interface by adding byte decoder; evidence is 1B–8B, hence scale-mismatched for this N64 student (P workshop). [Likelihood scoring](https://arxiv.org/abs/2512.14954); [BLD](https://aclanthology.org/2026.customnlp4u-1.9/).
- **Alignment local evidence:** E2a shows byte-equal minimal spans and p95 1–2 tokens on both sides for all tested teachers; N_T/N_S ranges roughly 0.86–0.95 for p1/BPE-12K, around 1.0–1.05 for SuperBPE-16K. This supports cache feasibility, not equality of distributions nor ranking in model quality. [E2A_ALIGN.md](../../../../AI_Coding_Projects/Tensor64/experiments/teacher_transfer_v1/tokenizer_choice_v1/E2A_ALIGN.md) (L).
- **Per output-type policy (all teachers):** Answers/chat: reserve distinct EOS/EOT/role controls and test exact prompt-template bytes; stories: compare BPB plus generated-token latency at 4K/8K/16K; Markdown: measure whitespace/newline/backtick and punctuation spans; controls: never merge or conflate special IDs with byte strings. There is no published genre-specific small-student winner. Byte fallback handles arbitrary bytes only if valid byte symbols are retained; add round-trip tests for every 0–255 byte, malformed UTF-8, EOS/EOT, and chat template.
- **Pass 4 log (2026-11-10):** new ACL evidence establishes BLD as byte-head approach with 1B–8B evidence; 2026 tokenizer objective/search study finds search procedure affects BPB more than objective; recursive BPE likelihood paper formalizes merge-prefix subset. 4K/8K teacher-specific quality and pass-count measurements remain open.

### Pass 5 — BPM/CSD implementation implications (2026-11-10)
- **All teachers:** BPM is now a strong on-policy cross-tokenizer candidate, not a tokenizer-selection result. It maps teacher next-token mass through a student byte trie, carries explicit residual mass, uses exact byte-prefix marginals for 1:1 and student-refines-teacher 1:N regions, and chain-factorized realized-path targets for spanning N:1/M:N regions. Paper says >99% positions meet the simple condition in its setup; results are from 9B–32B teachers, not <=100M students. BPE byte fallback gives usable byte strings but is insufficient alone: verify tokenizer decoding and special/control-token handling, and ensure no lossy normalization. [BPM paper](https://arxiv.org/abs/2607.22334) (R).
- **Pass accounting/cache:** BPM is on-policy: teacher scores are needed on student rollouts; in principle one teacher forward per sampled prefix position, with chunk/cache reuse possible, not a fixed guarantee of one pass per student token. Cache each teacher rollout's token IDs/logprobs, decoded byte offsets, teacher/student segmentation relation, stop-token set, and teacher prompt/template provenance; variable next-token histories for BPM's interior/span events prevent naïvely treating a static aligned logits row as universal. Exact subset likelihood scoring is a separate route: paper states exact subset likelihood and O(1) model evaluations/token, but this is recursive sequence scoring, not just native teacher logit slicing. [ICLR 2026 paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html) (P).
- **Adoption:** NeMo-RL X-Token guide now documents a functional native-chat test with a SmolLM2-135M student and Qwen3-1.7B teacher, including EOT and thinking alignment controls. This is closest to parity test precedent, but it is X-Token off-policy alignment, not proof of BPM nor an offline arbitrary-logit cache. KDFlow's shared-vocabulary baseline loses unmatched mass; DSKD adds trained projectors. tokenkit supports ALM but remains an adapter/training workflow. For Tensor64 use NeMo X-Token as a parity-test reference, exact-subset scorer as probability control, ALM/ULD as cross-tokenizer baselines, and BPM as the leading experimental OPD loss; do not adopt a tool without verifying license/runtime/cache compatibility. [NeMo guide](https://docs.nvidia.com/nemo/rl/nightly/guides/xtoken-off-policy-distillation.html), [KDFlow guide](https://kdflow.readthedocs.io/en/latest/user_guide/cross_tokenizer_kd/), [tokenkit](https://github.com/bminixhofer/tokenkit).
- **Pass 5 log:** newly opened primary sources clarified BPM exactness cases and stopping bridge, exact subset result, and NeMo native-chat parity tests. No <=100M tokenizer winner established; all teacher recommendations remain generic arms, not selected vocabularies.

### Pass 6 — subset validity and pruning cautions
- For every teacher still open (Nemotron, Qwen, Ling, Mellum, Gemma, Xing), strict merge-prefix BPE is structurally the cleanest exact-subset arm only when alphabet/normalizer/pretokenizer/special IDs match. It is not interchangeable with arbitrary token selection or “ancestor closure”: merge-skipping (`ignore_merges`) can make some tokens appear reachable that are not reachable under normal merges; formal reachability work calls this out. Test byte-level exhaustive round-trip and per-token re-encoding under actual tokenizer flags. [Reachability paper](https://aclanthology.org/2026.findings-eacl.341.pdf) (P).
- Prefix subsetting gives exact teacher likelihood scoring only under paper assumptions and does not imply simply slicing teacher softmax logits is exact for the prefix model. The nested-vocabulary preregistered study achieved bit-identical sliced logits but fixed-cap specialists beat shared multi-cap models by 2.96% BPB at 8K; separate fixed-size training remains priority. [Nested vocab study](https://arxiv.org/abs/2608.28151) (R).
- Pruned-BPE/DH-BPE are visible-vocabulary selection with latent/internal merge tokens, not teacher-token-only subsets: good construction baseline, but do not assume exact native-head KD or one-token teacher mapping. Output-type-specific 4K/8K/16K winners remain unknown. [Repo](https://github.com/Kshao09/Pruned-BPE-Tokenizer) (B).
- Runtime note: the inspected Go SentencePiece implementation explicitly does not support ByteLevel pretokenizer, though supports SentencePiece byte fallback; unsuitable as general N64 encoder for ByteLevel teachers without a different implementation. [goSentencePiece](https://github.com/tggo/goSentencePiece) (B).
- **Pass 6 log:** reachability under ignore-merges, measured cost of shared nested-vocab training, Pruned-BPE internal-token distinction and Go runtime compatibility are added. No N64-scale teacher-specific quality winner discovered.

## Seat draft ranking (t64-tok-sonnet, 15:41; hypotheses from E1, E2a, control; to be overwritten by measured E2b/E3)
Student candidates, all teachers (alignment cost is equal across them, see E2a): (1) p1-16K-style prefix-structured BPE, control-proven +0.021..0.027 BPB over independent 12K; (2) SuperBPE-16K, fewer tokens/byte, gated on b-7bk.10 N64 encode cost; (3) independent BPE-12K, smallest table, loses the control.
KD method ranking, all teachers: (1) ALM byte-span (E2a spans 1-2 tok p95, cache ~31-35 MB/1M student tokens) with CSD-style residual mass as the E4 variant; (2) exact likelihood scoring (2512.14954) only where student vocab is a subset of the teacher's (test per teacher; likely Nemotron/Qwen-family ByteLevel merges); (3) CE on teacher text as the control.
Per teacher differences are cost, not alignment: native head (Gemma4 262K, Qwen3.6 248K largest -> costlier top-K cache), thinking switch (LFM2.5 reasoning-only: thinking-token count decides cost; pending t-lfm-think-len), Xing4.0 SentencePiece (offset-based spans, verified in E2a).
Open: per-teacher subset-of-teacher-vocab test; teacher cost table from t-kd-teacher-speed.

## Subset-of-teacher-vocab test (seat, 15:55; subset_test.py, subset_test.json)
No existing student is a subset of any ByteLevel teacher: p1-16K / BPE-12K vocab is 92-95% inside Nemotron, Qwen3.6, LFM2.5, Granite, Mellum2, Ling (merges 70-92%); SuperBPE-16K only 70-74% (its superwords are not teacher tokens). Gemma4 (28%) is a non-ByteLevel mapping artifact, Xing4.0 untested (SentencePiece). So exact likelihood scoring (2512.14954 subset regime) needs a teacher-constrained student (prefix/subset of that teacher's merges); the best near-fit are LFM2.5 (95% vocab, 92% merges) and Nemotron (92%, 88%). Implication: for those teachers a "teacher-subset BPE 16K" candidate is worth an E1-style fit; for the rest ALM is the path.

## Pass log (seat, 16:12): research lane stopped by churn guard (4 passes <45 s, no RESULT.md); its LITERATURE_v1.md (43 KB, 160 URLs, 25-method table) is the synthesis of record
Per-teacher ranked strategy (from LITERATURE_v1 "Implications", cross-checked with E2a + subset_test):
1. Nemotron3.5: teacher-merge-closure subset 4K/8K/16K vs current 16K student; supervision BPM, ALM/CSD. Subset fit 92% vocab / 88% merges, so a closure arm is cheap.
2. Qwen3.6: closure-preserving subsets 4K/8K first, then BPM/CSD and byte scoring (74% merges, closure needed).
3. Ling3.0: native closure subsets 4K/8K, BPM; check normalization boundaries (81% merges).
4. Mellum2: closure challenger vs existing student, BPM/CSD, emphasise whitespace and chat-turn control tokens (instruct teacher).
5. Gemma4: confirm special/control and byte-fallback semantics before building subsets (non-ByteLevel, offsets path in E2a); largest head (262K) so top-K cache cost dominates.
6. Xing4.0: SentencePiece-specific; no BPE closure; ALM/byte likelihood + CSD, watch document-start dummy-prefix edge case.
Extra rows: LFM2.5 closest to subset (95%/92%), thinking-token cost pending; Granite4.1 tokenizer only.
Decision protocol (LITERATURE_v1): no default 16K freeze; per eligible teacher compare 4K/8K/16K students with identical reserved control IDs, a teacher-closure arm and an independent-BPE arm. Newer 2026 methods to carry as E4 variants: BPM, CSD, ESCD, SimCT, X-Token, E-SCOT.
Integration trigger: queue "teacher-closure subset BPE 4K/8K/16K fit for Nemotron, LFM2.5, Qwen3.6" (Terra medium) when a Codex slot frees; then Web Extra High review of this doc.

## Web Extra High review integrated (seat, 17:40; web-runs/t64-tok-design-review-20261110/reply.md) - supersedes the "Seat draft ranking" above where they differ
- Rank experiments, not winners. Notation: P16 = p1 16K (control), I12 = independent 12K, S16 = SuperBPE 16K (gated on b-7bk.10), C16 = frequency/dependency-closed source BPE 16K (existing teacher-specific students), T16/T8/T4 = ordered source-merge-prefix subsets. C16 and T16 are different experiments.
- Common order (all teachers): Nemotron P16>T16>C16>I12>T8>S16>T4; Qwen3.6, Ling3.0, Mellum2 C16>P16>T16>I12>T8>S16>T4; Gemma4, Xing4.0 P16>normalizer-aware T16>I12>T8>S16>T4; LFM2.5 (exploratory) P16>T16>I12>T8>S16>T4. KD: CE + verified final-answer SeqKD > ALM > Phan exact only where T is certified > BPM > CSD; LFM2.5 is reasoning-only, so final-answer SeqKD and ALM conditional on the actual think+answer prefix, never silently drop thoughts.
- One flip measurement per teacher: two-seed paired, clean held-out answer BPB at matched FLOPs, with factual/EOT non-regression; physical N64 ms/answer breaks ties.
- Corrections accepted: (1) subset_test compares strings and unordered merge strings, not ranks/ancestry/canonical encodes/pretok/controls; 92-95% does not mean closure is cheap or Phan-exact. (2) Gemma4 (BPE, space->U+2581), Ling (BPE, NFC) and Xing (SentencePiece model_type=2 = BPE) all allow a conditional source-structure study; Xing must not be dismissed. (3) E2a: 100% byte coverage is by construction (common end of same string), byte_equal_offsets is written True, ">16-token share 0.0" is rounded; E2a is feasibility only. SuperBPE has ~9-11K many-to-one spans vs ~0.6-2.4K for P16; the 31-35 MB/1M cache is a formula. (4) control: +0.0206..0.0266 is the joint bootstrap CI (raw seed gaps +0.0106, +0.0366); CE forks disagree; P16 is a separate DCLM-fitted BPE, so it is not evidence for teacher-merge superiority.
- First GPU0 plan: E2b on Mellum2-Instruct publisher Q8_0 (~12.9 GB, smallest head 98K; verify post-trained identity, chat/EOT, teacher-forced logP; fall back to Ling official FP8, never Base): 64-128 stratified positions, full fp32 logZ, byte/control mask, span counts, GPU-s per 1M student positions, top-K mass; replay one native score cache against P16/I12/C16. Then E3 Mellum C16 vs P16, two paired seeds, CE+SeqKD only; ALM-vs-CE is E4.

## LFM2.5-8B-A1B post-trained thinking length (seat, 18:20; computed from E:\Tensor64\lfm-think-len\run\top64-*.jsonl, 150 prompts/arm, think = tokens between <think> 124901 and </think> 124902; model SHA 4923ec14 matches the official Q4_K_M)
- bare question: thinking tokens median 550.5, p90 1046, max 1956; whole reply median 979.5, max 2733; 150/150 closed </think> and reached EOT.
- with Ultra persona system prompt: thinking median 359.5, p90 563, max 1198; whole reply median 397.5, max 1222; 150/150 closed and reached EOT.
- No thinking-off switch exists (reasoning-only), so LFM2.5 cannot meet the "post-trained, thinking off" KD rule as a soft-label teacher; per the Web review use verified final-answer SeqKD only, or ALM conditional on the real think+answer prefix. Budget ~360-550 median thought tokens per answer in teacher GPU cost.

## SuperBPE N64 encode cost (b-7bk.10 result, lane t64-tok-superbpe)
Physical ABBA, exact IDs: 76-byte prompt SuperBPE 394 ms vs p1 25.8 ms (15.3x); 120-byte 992.7 ms vs 54.7 ms (18.2x). Cart +7.7 KB; non-ASCII unsupported. Note tokenizer_choice_v2/bpe-16384 is an independent BPE (not p1); both measured. S16 stays gated: it must win completed-answer ms on E3, with ~1 s prompt encode counted against it. Raw runs: Tensor64-Private/working/t64_superp1_console_*.

## SuperBPE heap encoder (b-7bk.15, b3835d41) supersedes the encode-cost gate above
Console encode ABBA, IDs exact: 76B heap 32.3 ms (naive 394, p1 25.8); 120B heap 51.9 ms (naive 993, p1 54.6). Cost gap was the naive merge, not SuperBPE. Stack 9.2 KB (use static BSS in production). S16 encode cost is now ~p1 at >=120B; promotion depends only on E3 paired answer BPB and ms/answer.

## Pass t-train.8.7 (t-tok-closure-fit, {{dt}}): built teacher-closure subset BPEs (4K/8K/16K) for Nemotron3.5, LFM2.5, Qwen3.6 under /Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v4/; E1 and e2a_align metrics in RESULTS_SUMMARY.json.

## T-prefix tokenizers built (t-train.8.7, 811cfbf9)
tokenizer_choice_v4: ordered source-merge prefixes 4K/8K/16K for Nemotron, LFM2.5, Qwen3.6 (roundtrip pass). Bytes/tok 4K/8K/16K: Nemotron 3.35/3.82/4.23, LFM 3.38/3.86/4.28, Qwen 3.35/3.82/4.24; p1-16K 4.30, bpe-12K 4.14. T16 compresses ~1.5% below P16: a certified-exactness candidate (Phan regime), judged at E3 by paired BPB. Not built yet: Mellum, Ling, Gemma4, Xing T-prefixes.

- Pass 2 (t-tok-closure-fit): closure fit built for Mellum2, Ling-3.0-tiny (4K/8K/16K); certified Gemma4 (space->▁/dummy-prefix) and Xing4.0 (SPM model_type=2) incompatible with byte ABI and skipped.
## Closure-fit pass 2 (44d6f13e) and Web design review (t64-tok-design-review-20261110)
- Built T4/T8/T16 for Mellum2 and Ling3.0 (E1 panel evaluated). Gemma4 and Xing4.0 skipped: no 256-byte ByteLevel base or merges json; a source-normalizer-aware T16 is a separate study, not a ByteLevel subset.
- Review edits adopted: rank experiments, not winners; notation P16/I12/S16/C16/T16/T8/T4; C16 and T16 are different experiments; subset percentages are string-set overlaps, not ranks or ancestry; E2a 100% byte coverage is forced by the shared string; the 30-35 MB/1M cache is a formula; raw seed gaps +0.01056 and +0.03661 BPB, the +0.0205..+0.0266 is the joint bootstrap CI.
- Gemma4/Xing families corrected to BPE (not non-BPE); conditional source-structure study only after piece-to-byte and BOS/EOT parity certification.
- First GPU runs: E2b Mellum2 Instruct Q8_0 (full logZ, byte/control mask, span cases, replay vs P16/I12/C16), then E3 Mellum C16 vs P16, two paired seeds, CE + final-answer SeqKD only, matched FLOPs; ALM-vs-CE reserved for E4.

## KD-teacher evidence: Nemotron 3.5 Lightning 30B-A3B IQ4_XS, single mode (t64-tok-sonnet, 2026-11-11 02:15 PST; GPU1 job 153, summary E:\Tensor64\kd-scorer-single-153\summary.json)
- Setup: native scorer, batch 1, server cache off, matched context, post-trained checkpoint, thinking-off prompt path; 2,500 windows, 134,549 positions (kd-teacher-speed-pass3 input). Captured mass = top-128 probability mass against the full-vocabulary logZ (recompute error <= 1.0e-10), which replaces the earlier renormalised ~1.0000 caveat.
- Captured mass at K=128: mean 0.9972, median 0.99994, p90 0.9999995, min 0.5627. Per-position, so a few high-entropy positions lose up to 44% of mass; top-128 is a good soft-label cache for typical positions and weaker at rare high-entropy ones (measure the fraction below 0.9 before choosing K or a tail residual term).
- Throughput: 28.6 positions per decode-second (synchronised native decode only, 4,706 s for 134,549 positions on one RTX 4090; excludes model load, template and I/O). Whole job took ~87 min wall.
- Mellum2 Instruct single-mode (the same harness) is queued as GPU1 job 160; GPU0 is busy with the graphbreak bisect.
- Caveat still open: batch/single native differences up to 0.31 nats at 69/337 positions (jobs 150/152), same order as server cache on/off noise (0.0133/0.1012/0.3738 median/p90/max); single mode is the reference, the batched scorer is the faster path pending a calibrated gate.

## KD-teacher evidence: Mellum2-12B-A2.5B-Instruct Q8_0, single mode (t64-tok-sonnet, 2026-11-11 02:22 PST; GPU1 job 160, summary E:\Tensor64\e2b-mellum-single-160\summary.json)
- 96 stratified windows, 1,743 positions, batch 1, full-vocab logZ (recompute error <= 9.5e-11). Top-128 captured mass: mean 0.9828, median 0.9964, p90 0.99998, min 0.547. Lower than Nemotron (mean 0.9972 / median 0.99994 on 134,549 positions): Mellum's soft labels are flatter, so K=128 leaves ~1.7% mass on average and a tail/residual term matters more. Small sample (1,743 positions): do not compare the two means as final; extend Mellum to a Nemotron-size window set before deciding K.
- Throughput 42.0 positions per decode-second (41.5 s decode; Q8_0 on one 4090), versus Nemotron IQ4_XS 28.6.

## KD-teacher evidence, matched windows: Mellum2 vs Nemotron on the same 2,500 windows (t64-tok-sonnet, 2026-11-11 04:35 PST; GPU1 jobs 153/162/163; E:\Tensor64\kd-scorer-single-153\teacher_compare.json) - CORRECTS the earlier "Mellum is flatter" note
- Same 2,500 windows, batch-1 native single mode, full-vocab logZ. Nemotron (153): 134,549 positions, top-128 mass mean 0.9972, 28.6 positions per decode-second, 0.04% of windows with mean mass < 0.9. Mellum (162 windows 1-1,000 + 163 windows 1,001-2,500): 136,411 positions, mean 0.9982, 42.8 positions per decode-second, 0% of windows < 0.9.
- Paired per window (Mellum minus Nemotron mean mass): mean +0.0011, median +0.0003, Mellum lower in only 19.5% of windows. So on matched text Mellum's top-128 captures slightly MORE mass; the earlier 0.9828 came from the 96 stratified E2b windows (a harder, different text mix), not from Mellum being flatter. K=128 is adequate for both on typical text; the tail concern applies to the hard stratified windows.
- Throughput: Mellum Q8_0 is 1.5x Nemotron IQ4_XS per decode-second (42.8 vs 28.6).

## E3 first result: answer BPB, Mellum C16 vs P16 (t64-tok-sonnet, 2026-11-11 04:42 PST; GPU0 job 170, GPU1 job 171; panel = 391 held-out single-turn reference answers, training prompts excluded; trainers 130-133, 179 steps/arm, grounded SeqKD+CE on 1,589 verified rows)
- Seed 1996: P16 3.1006 BPB, C16 = P16 - 0.2404. Seed 1997: P16 2.7135 BPB, C16 = P16 - 0.7567. Mean C16 minus P16 = -0.4986 BPB (C16 better in both seeds). The lane notes two seeds do not establish significance; absolute BPB is high (179-step runs are barely trained) and the seed-to-seed spread (0.24 vs 0.76) is large, so treat as direction only. Seeds 1998-2003 and the no-teacher CE-only control (reviewed references as targets) are queued to settle it.
- Per-token training loss (P16 4.5703 vs C16 4.2602, seed 1996) is NOT comparable across tokenizers; BPB is the metric.

CORRECTION (t64-tok-sonnet, 2026-11-11 05:32 PST) to the E3 first-result entry above: the BPB values I quoted as "P16" were C16's. Correct per-arm answer BPB (391 held-out answers): seed 1996 P16 3.3410, C16 3.1006 (delta -0.2404); seed 1997 P16 3.4703, C16 2.7135 (delta -0.7567); mean delta -0.4986. Conclusion (C16 better in both seeds, direction only) is unchanged.

## E3 update: 7 of 8 seeds scored, the early "C16 wins" does not hold (t64-tok-sonnet, 2026-11-11 06:40 PST; answer BPB, 391 held-out answers, 179-step runs; seed 2001 scoring pending behind Qwen job 202; raw values from gpu*-queue\done\*answer-bpb*.log)
- C16 minus P16 per seed: 1996 -0.240, 1997 -0.757, 1998 -0.026, 1999 +0.197, 2000 +0.043, 2002 +0.812, 2003 -0.471. Mean -0.063, SD 0.504, SE 0.191; C16 better in 4 of 7. Same-arm seed-to-seed SD is 0.28 (P16) and 0.26 (C16): the 179-step runs are dominated by seed noise (BPB range 2.69-3.50), so the first two seeds' -0.5 mean was luck, not a tokenizer effect. Nothing here distinguishes C16 from P16.
- CE-only control (reviewed references as targets, no teacher, seed 1996): P16 3.342, C16 3.426 (C16 +0.085); SeqKD-minus-CE for P16 seed 1996: 3.341 vs 3.342 (no difference). No evidence yet that grounded SeqKD helps at 179 steps.
- Decision rule: do not choose a tokenizer from this set. The ~2,000-step pair (jobs 240/241, scoring 250/251; seed 1996) is the first measurement past the noise floor; even that is one seed, so a decision needs either more long seeds or a paired long run with a loss curve at matched tokens. Supersedes the 04:42 and 05:32 entries above.

## KD-teacher evidence: Qwen3.6-35B-A3B Q4_K_M, single mode, three-teacher comparison on the same 2,500 windows (t64-tok-sonnet, 2026-11-11 07:50 PST; GPU1 job 202; E:\Tensor64\kd-scorer-single-153\qwen_compare.json)
- Qwen3.6-35B-A3B-UD-Q4_K_M (unsloth, SHA ac0e2c11..., post-trained, thinking OFF: the logged first prompt ends `<|im_start|>assistant\n<think>\n\n</think>`): 134,070 positions, top-128 mass vs full logZ mean 0.9956, min window mean 0.9275 (no window below 0.9), min position mass 0.416, 30.8 positions per decode-second (batch 1, expert offload).
- Same windows: Nemotron IQ4_XS 0.9972 / 28.6 pos/s (min window mean 0.890, 0.04% of windows below 0.9); Mellum2 Q8_0 0.9982 / 42.8 pos/s. Paired per window, Qwen minus Nemotron mean -0.0013 (median -0.0004), Qwen lower in 63% of windows. So all three teachers capture >99.5% of probability mass at K=128 on typical text; Qwen's larger vocabulary (248k) leaves slightly more tail but no window is poor. K=128 soft labels are adequate for all three; the choice between them rests on tokenizer fit and answer quality, not mass.
- Throughput ranking (batch-1 native, one 4090): Mellum 42.8 > Qwen 30.8 > Nemotron 28.6 positions/s. The Q2_K_XL file was deleted after the Q4 passed its thinking-off check; the earlier Q2 job (200) was never run to completion.

## KD-teacher selection rule (tensor64-lead via t64-tok-sonnet, 2026-11-11 08:00 PST)
Choose the KD teacher by quality first, then captured mass, then throughput (throughput is a cost, not quality). Top-128 mass does not separate Nemotron (0.9972), Mellum (0.9982) and Qwen3.6 Q4 (0.9956), so it cannot justify a pick. Quality axis, cheapest first: (1) each teacher's log-likelihood / answer BPB of the reference answers on the same 391 held-out answers with its thinking-off template (jobs 252-254 on GPU1); (2) if (1) is close, a student KD pilot per teacher at 2,000 steps, same seed and tokenizer arm, queued only after the long E3 pairs show whether 2,000 steps clears the seed noise. Per-teacher tokenizers stay open: no early freeze.

## E3 long-run finding: 2,000 steps over the 1,589 verified rows is memorisation, not a tokenizer measurement (t64-tok-sonnet, 2026-11-11 08:20 PST)
- Seed 1996 long P16 (job 240, 2,000 steps = 322 epochs over 1,589 rows, 262M tokens seen): final train loss 0.0271, held-out answer BPB (391 answers, job 250) 7.816, versus 3.34 for the 179-step P16 of the same seed. C16 long (241) is at train loss 0.069 by step 624. The model memorises the tiny SFT set and held-out BPB rises past 2x; BPB at 2,000 steps is worse than at 179 steps.
- Also: these runs start from random init (step-1 loss 9.70), so even the 179-step runs only measure a barely trained net (answer BPB ~3.0-3.5, seed SD 0.27). An E3 on 1.6k SFT rows cannot separate tokenizers: at 179 steps it is noise, at 2,000 steps it is memorisation.
- Eight-seed table (179 steps, C16 minus P16, answer BPB): -0.240, -0.757, -0.026, +0.197, +0.043, +0.812, -0.208 (2001), -0.471; mean -0.081, SD 0.47. No separation.
- Action taken: the queued long trainers 261-265 and scoring 270-276 moved to held\ (not deleted); 240/241/260 left to finish. Proposed E3 v2: train both tokenizer arms on the same STREAMED pretraining-scale corpus (the existing 80k-step pipeline path that reached loss ~2.6), 2-4k steps, one seed first, with val_nll on a held-out mix + answer BPB, SFT answers only as the final stage; compare at matched tokens and bytes.

## E3 v1 RETRACTED; E3 v2 approved (tensor64-lead decision via t64-tok-sonnet, 2026-11-11 08:12 PST)
E3 v1 (Mellum C16 vs P16, random init, 1,589 SFT rows) is retracted as a tokenizer measurement: 8 seeds at 179 steps give C16-minus-P16 answer-BPB mean -0.081, SD 0.47 (noise); the 2,000-step pair memorises (train loss 0.027, held-out answer BPB 7.82). Long jobs 240/241/260 were run then killed (241 and 260 killed at 08:06), 251 and 261-265/270-276 held. E3 v2 (lane t-e3v2-pipeline): both tokenizer arms on the same streamed pretraining-scale corpus, matched bytes and tokens, val_nll per byte on a held-out mix plus answer BPB, SFT only last, one seed first; GPU0 never idle: the arm the existing streamed path supports becomes that arm's pretrained base. Teacher quality (jobs 252-254) and per-teacher tokenizers stay open.

## KD-teacher quality axis, first number: Mellum2-12B-A2.5B-Instruct Q8_0 reference-answer BPB (t64-tok-sonnet, 2026-11-11 08:42 PST; GPU0 job 253; E:\Tensor64\teacher-answer-quality-253-mellum\answer-quality.json)
- 391 held-out single-turn reference answers (panel SHA256 5593b9d1...), thinking-off chat template, native single mode: 14,234 answer tokens, 71,820 answer bytes, NLL 46,150.8 nats = 3.242 nats/token = 0.927 bits per byte. Nemotron (252) and Qwen3.6 Q4 (254) pending; compare per row with the paired tool (lane t-kd-scorer-batch, commit fe727d54). Lower BPB = the teacher assigns the reference answers higher probability (a quality proxy, not a style measure).

## KD-teacher quality axis: all three teachers scored (t64-tok-sonnet, 2026-11-11 08:58 PST; GPU jobs 252/253/254; E:\Tensor64\teacher-answer-quality-{252-nemotron,253-mellum,254-qwen}\answer-quality.json; 391 held-out reference answers, panel SHA256 5593b9d1..., thinking-off templates, native single mode, per-row values in per_prompt)
| teacher | quant | answer BPB | nats/token | top-128 mass (2,500 windows) | positions/s |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | UD-Q4_K_M | 0.8488 | 3.031 | 0.9956 | 30.8 |
| Nemotron-3.5-Lightning-30B-A3B | IQ4_XS | 0.8672 | 3.053 | 0.9972 | 28.6 |
| Mellum2-12B-A2.5B-Instruct | Q8_0 | 0.9271 | 3.242 | 0.9982 | 42.8 |
- Paired per row (BPB from summed NLL over summed bytes; bootstrap over rows, 2,000 resamples, seed 1): Qwen minus Nemotron -0.0185 [-0.0250, -0.0120] (Qwen better in 231/391 rows); Qwen minus Mellum -0.0783 [-0.0871, -0.0698] (315/391); Nemotron minus Mellum -0.0598 [-0.0691, -0.0510] (289/391). All three orderings exclude zero.
- Reading under the agreed rule (quality, then mass, then throughput): Qwen3.6 leads on quality, Nemotron second (a small 2% gap but resolved), Mellum clearly third (7-9% worse); captured mass is within 0.003 for all three and does not decide; throughput favours Mellum (+39% over Nemotron), Qwen and Nemotron are close. Provisional ranking Qwen > Nemotron >> Mellum; Mellum, the teacher used in E3 v1 SeqKD generation, is the weakest by likelihood of the reference answers. Not final: this is likelihood of one 391-answer panel (a single style/domain), it measures reference-answer fit not KD usefulness, and it ignores tokenizer alignment to the student (Qwen vocab 248k, Nemotron 131k, Mellum 98k, and C16/P16 are 16K). The deciding evidence stays the student KD pilot per teacher once E3 v2 shows what clears the noise. Per-teacher student tokenizers stay open.

## KD-teacher quality axis: Ling, Gemma4, Granite added (t64-tok-sonnet, 2026-11-11; GPU jobs 320/321/323 run 13:03-13:13 PST by t-tok-ops; E:\Tensor64\teacher-answer-quality-{320-ling,321-gemma,323-granite}\answer-quality.json; same 391-answer panel SHA256 5593b9d1..., answer-only targets, 71,820 answer bytes)
| teacher | quant | answer BPB | nats/token | answer tokens |
|---|---|---|---|---|
| Ling-3.0-tiny | Q4_K_M | 0.8551 | 3.075 | 13,841 |
| Granite 4.1 3B instruct | Q4_K_M | 1.1664 | 4.177 | 13,900 |
| Gemma 4 26B-A4B-it | Q4_K_M (bartowski) | 1.4284 | 5.141 | 13,832 |
- MEASURED (reference BPB only; a style/fit proxy, not correctness). Combined ranking with the table above: Qwen 0.849 < Ling 0.855 < Nemotron 0.867 < Mellum 0.927 < Granite 1.166 < Gemma4 1.428. Ling is a close second to Qwen at far lower cost class. Gemma4's prompt ends in an empty thought channel (thinking off), so its high BPB is not an obvious template fault, but it is far from the others and deserves a template/reference-style check before anyone drops it. Xing4.0 (job 322) failed: llama.cpp lacks its architecture; job 324 waits on the b12174 build. LFM2.5 think/answer arms are unrun. No top-128 mass or throughput measured for these three here.

## Web Extra High review of the KD-teacher selection rule: integrated (t64-tok-sonnet, 2026-11-11 12:40 PST; run t64-kd-teacher-selection-review-20261111, commit 59b900b2, RESULT.md addendum in tokenizer_choice_v1/)
ADOPT: (1) the selection rule is quality > mass > throughput but QUALITY is now primarily source-grounded answer CORRECTNESS, not reference BPB: reference BPB is a cheap fit proxy (a teacher with the reference style or wording can win BPB while giving wrong/overlong/unsupported answers). Cheapest order: (a) existing b-tox matched 391-answer BPB + identity/grounding audit + P16 length/ASCII/EOT checks; (b) a shared blind-reviewed 128-prompt screen from EVERY eligible teacher (32 each: source-grounded QA, brief persona/chat, multi-turn instruction fidelity, ASCII/format/EOT; generation = native post-trained chat, thinking off, greedy, pinned template; answer length counted in P16 STUDENT tokens, target 24-64; the teacher never sees the reference), expanding to 512+ cluster-distinct reviewed prompts for finalists (a 128 screen only removes gross failures: MDE about 11 pp; 512 about 5.5 pp); (c) teacher x student-tokenizer byte-span / tail / entropy matrix on short hard windows; (d) only for finalists a short shared-base student fork. (2) A teacher is a quality winner only if its correctness beats every viable finalist by >= 5 pp with a 95% paired cluster-bootstrap interval excluding zero and no worse hallucination/EOT; otherwise quality tied, then reference BPB >= 0.020 with CI excluding zero; throughput is only a cost tie-break. (3) Top-128 mass on typical windows is a truncation-fidelity gate, not a quality axis: add K=32/64/128/256, the fraction of positions with captured mass < 0.90, full-logZ entropy and residual, on target answers and hard text (tail events exist: Qwen min position mass 0.416, Nemotron 0.563). (4) Per-teacher student tokenizers stay open; round-trip, normalisation, byte-fallback, control IDs/EOT and ALM p50/p95 span cost for every teacher x {P16, I12, C16, feasible teacher T4/T8/T16}; test ordered source-merge subset exactness, not unordered vocab-string overlap. (5) LFM2.5: test option (a) first (final-answer-only SeqKD after the teacher's own thinking, thoughts removed from student inputs and targets), option (b) (<= 64 student-token visible thoughts, >= 200 accepted traces else NO DATA) second, option (c) (answer soft labels conditioned on hidden thought) last/deferred (privileged-context mismatch); LFM reference BPB must not enter the thinking-OFF league table.
ADOPT (cost view): a 2,000-step single-seed student pilot per teacher is NOT affordable or powered (7 teachers x 1 seed = 17 GPU-h, 4 seeds = 68 GPU-h at 60k tok/s optimistic; at paired SD 0.47 BPB, 174 matched seeds are needed for a 0.10 BPB effect, 4 seeds detect only 0.66) and repeated-SFT overfit makes it worse; the plan is the cheap proxies first, then a 32-update shared-base fork (2.3 min/teacher/seed) only on the top two finalists and only with a counted <= 100M-parameter pretrained base, 20k+ distinct grounded prompts (>= 12 MiB accepted bytes, intersection across teachers) and a CE-only reviewed-answer control. REJECT nothing outright; adopt as stated, except note the open question below.
OPEN QUESTION for the lead/owner: the checked-in E3 v2 architecture measures 932,138,496 total parameters (805.3M EngramV2 table, 126.8M non-table, about 428 MB deployed table). The Web review treats the 100M cap as total parameters and says no teacher pilot may use a base that violates it. Please confirm whether the cap applies to total, resident, or active parameters (the cartridge-resident INT4 Engram design suggests resident/active), since this gates the shared-base fork.

## Per-teacher tokenizer builds, E1 and E2a (t-tok-ops, 2026-11-11)

Inputs: fit_v3 SHA `b76ef8044a1cd82d889ade66f0cdaed134b13cec0bfec87e7a0ac23217e3f88c` (17,802 rows); E0 dev panel SHA `374105850a24c9054cf7171ad20f79693ae578a8dfa963f0ecdaa5473bac74d2` (932 items); E2a panel `tokenizer_choice_v2/lockbox.jsonl` SHA `3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957` (2,214 normalized prompt/answer texts). Raw metrics and source hashes: `/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v4/per_teacher_pass_20261111.json`.

E1 bytes/token = normalized ASCII reference bytes / student tokens. Vocab use = distinct regular IDs observed in E0 dev references / non-control vocab size; byte coverage = exact round-trip bytes / total reference bytes. All candidates and native teacher tokenizers had 100% byte round-trip, zero unknown pieces. Student controls are the shared T64 IDs 0–8; no ordinary E0 text emitted a control ID. E2a cache sizes are decimal MB from the existing 12B/native-token + 24B/span formula; failed texts = 0. These are tokenizer-fit and alignment feasibility measurements, not teacher-quality or student-quality results.

### Families and build disposition

- **Ling-3.0-tiny** — HF BPE, 156,891 model vocab / 156,635 merges, ByteLevel pretokenizer and all 256 byte bases; source SHA `40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60`. Source normalizer is NFC, which is identity on the normalized-ASCII ABI. Existing builder drops that no-op normalizer, preserves the ByteLevel pretokenizer/decoder, and remaps the candidate controls to T64 IDs 0–8. Existing C4/C8/C16 receipts match this source and fit_v3.
- **Gemma 4 26B-A4B-it** — HF BPE, 262,144 model vocab / 514,906 merges, but not ByteLevel; source SHA `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`. Its normalizer replaces spaces with U+2581 and its pretokenizer splits spaces as `MergedWithPrevious`; there is no 256-symbol ByteLevel alphabet. `build_teacher_closure` fails with `source lacks all byte bases`. Keep P16/I12 baselines; teacher-conditioned student BPE is a build-lane follow-up.
- **Xing4.0-29B-A4B** — SentencePiece BPE ModelProto, model_type 2, 131,072 pieces, byte_fallback=true with 256 byte pieces; source SHA `fdcbbfdf8655a2e8b8a9fe478de0e9347e857c9b043f9752d04ed660286c3ac5`. Normalizer is identity with `add_dummy_prefix=true`, `escape_whitespaces=true`, and `remove_extra_whitespaces=false`; native unk/BOS/EOS/pad IDs are 0/1/2/3. The current builder requires HF ByteLevel BPE JSON and cannot read this ModelProto (confirmed UnicodeDecodeError). Keep P16/I12 baselines; SentencePiece-to-byte mapping and teacher-conditioned BPE are build-lane follow-ups.
- **Granite 4.1 3B** — manifest-pinned tokenizer SHA `e2bad66439538cb4d5a7580680932432ed9ece9d3b8577e675512bdf11599253`; HF ByteLevel BPE, 100,352 model vocab / 100,000 merges, no normalizer, full byte alphabet. Built C4/C8/C16 with the existing closure-fit function from this tokenizer and fit_v3; all receipts include matching source and corpus SHAs.
- **LFM2.5-8B-A1B** — HF ByteLevel BPE, 124,893 model vocab / 293,320 merges, no normalizer, full byte alphabet; source SHA `695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41`. Existing C4/C8/C16 receipts match. LFM remains reasoning-only; these text-only E1/E2a numbers do not remove its thinking-conditioned answer path.
- **Mellum2-12B-A2.5B-Instruct** — HF ByteLevel BPE, 98,304 model vocab / 98,013 merges, no normalizer, `Digits(individual_digits=true)` then ByteLevel, full byte alphabet; source SHA `58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a`. Rechecked existing C4/C8/C16 receipts, including C16.

### Gemma4 and Xing4.0 teacher-conditioned BPE: rebuilt with receipts (t64-tok-sonnet, {{dt}}; replaces the 2026-11-11 withdrawal)

The earlier TC4/TC8/TC16 rows (fde674e5) had no receipts and are discarded; their files and numbers are not used. `build_tc_tokenizers.py` rebuilds all six: fit_v3 (17,802 rows, 0 teacher-cut failures) is cut at the teacher's own token ends (Gemma4 offsets, Xing4.0 SentencePiece pieces), the pieces are the BPE words so no merge crosses a teacher boundary, and the trained vocab/merges sit in the p1-16K envelope (same ByteLevel pre-tokenizer, decoder, T64 controls 0-8). Every build reached its target size and passed the ABI checks in its receipt (contiguous ids, controls equal to p1, 256 byte bases, merge closure, no duplicate merge, envelope equal to p1, zero round-trip failures on the E0 and E2a panels and all ASCII bytes). Metrics are computed by the same E1 (E0 dev references, 932 items) and `e2a_align.audit` (2,214 texts) code as the other rows. MEASURED; no console data.

| Teacher | Student | Vocab | E0 bytes/token | E2a answer bytes/token | Vocab use (E0) | N_T/N_S | Spans/N_S | Span tok p95 (T/S) | Cache MB per 1M student tok | Receipt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Gemma4 | TC4 | 4,096 | 3.2169 | 3.4153 | 65.97% | 0.6915 | 0.6880 | 1/3 | 24.81 | `tc_receipts/Gemma4-TC4096.receipt.json` |
| Gemma4 | TC8 | 8,192 | 3.5579 | 3.8441 | 47.15% | 0.7887 | 0.7840 | 1/3 | 28.28 | `tc_receipts/Gemma4-TC8192.receipt.json` |
| Gemma4 | TC16 | 16,384 | 3.8312 | 4.2168 | 29.58% | 0.8807 | 0.8744 | 1/2 | 31.55 | `tc_receipts/Gemma4-TC16384.receipt.json` |
| Xing4.0 | TC4 | 4,096 | 3.2222 | 3.4122 | 66.21% | 0.7236 | 0.7189 | 1/3 | 25.94 | `tc_receipts/Xing4.0-TC4096.receipt.json` |
| Xing4.0 | TC8 | 8,192 | 3.5601 | 3.8355 | 47.24% | 0.8242 | 0.8177 | 1/2 | 29.51 | `tc_receipts/Xing4.0-TC8192.receipt.json` |
| Xing4.0 | TC16 | 16,384 | 3.8307 | 4.2096 | 29.51% | 0.9204 | 0.9116 | 1/2 | 32.92 | `tc_receipts/Xing4.0-TC16384.receipt.json` |

Reading: TC16 is about 1% below P16 on E0 bytes/token (3.831 vs 3.870), so teacher conditioning buys alignment (N_T/N_S 0.88 Gemma4, 0.92 Xing4.0), not compression. It is evidence for the alignment cost only; BPB and answer quality still need E3-style paired runs.

### E1 on E0 dev references

| Teacher | Student | Vocab | Bytes/token | Vocab use |
|---|---|---:|---:|---:|
| Ling3.0 | native teacher tokenizer | 157,153 | 4.1879 | 2.03% |
| Ling3.0 | C4 / C8 / C16 | 4,096 / 8,192 / 16,384 | 3.2314 / 3.5697 / 3.8719 | 47.13% / 30.84% / 18.15% |
| Gemma4 | native teacher tokenizer | 262,144 | 4.1831 | 1.20% |
| Gemma4 | P16 / I12 (common baselines) | 16,384 / 12,288 | 3.8697 / 3.7561 | 18.37% / 23.44% |
| Xing4.0 | native teacher tokenizer | 131,072 | 4.1338 | 2.36% |
| Xing4.0 | P16 / I12 (common baselines) | 16,384 / 12,288 | 3.8697 / 3.7561 | 18.37% / 23.44% |
| Granite4.1-3B | native teacher tokenizer | 100,352 | 4.2256 | 3.20% |
| Granite4.1-3B | C4 / C8 / C16 | 4,096 / 8,192 / 16,384 | 3.2622 / 3.5991 / 3.9088 | 46.27% / 30.62% / 18.08% |
| LFM2.5 | native teacher tokenizer | 125,017 | 4.1409 | 2.57% |
| LFM2.5 | C4 / C8 / C16 | 4,096 / 8,192 / 16,384 | 3.2527 / 3.6058 / 3.9078 | 47.20% / 31.05% / 18.24% |
| Mellum2 | native teacher tokenizer | 98,304 | 4.0710 | 3.23% |
| Mellum2 | C4 / C8 / C16 | 4,096 / 8,192 / 16,384 | 3.1453 / 3.5072 / 3.8035 | 46.71% / 30.95% / 18.28% |

### E2a, each candidate against its own teacher

| Teacher | Student | N_T/N_S | Spans/student token | Span bytes p95 | Teacher/student tokens p95 | Cache MB / 1M student tokens |
|---|---|---:|---:|---:|---:|---:|
| Ling3.0 | C4 / C8 / C16 | 0.6918 / 0.7902 / 0.9024 | 0.6912 / 0.7896 / 0.9015 | 10 / 10 / 10 | 1/4, 1/3, 1/2 | 24.9 / 28.4 / 32.5 |
| Gemma4 | P16 / I12 | 0.9020 / 0.8588 | 0.8704 / 0.8292 | 10 / 10 | 1/2, 1/2 | 31.7 / 30.2 |
| Xing4.0 | P16 / I12 | 0.9452 / 0.8998 | 0.9061 / 0.8641 | 10 / 10 | 1/2, 1/2 | 33.1 / 31.5 |
| Granite4.1-3B | C4 / C8 / C16 | 0.6869 / 0.7881 / 0.9050 | 0.6863 / 0.7875 / 0.9042 | 10 / 10 / 10 | 1/4, 1/3, 1/2 | 24.7 / 28.4 / 32.6 |
| LFM2.5 | C4 / C8 / C16 | 0.7000 / 0.8031 / 0.9184 | 0.6993 / 0.8022 / 0.9174 | 10 / 10 / 10 | 1/3, 1/3, 1/2 | 25.2 / 28.9 / 33.0 |
| Mellum2 | C4 / C8 / C16 | 0.6829 / 0.7899 / 0.8916 | 0.6825 / 0.7894 / 0.8908 | 10 / 10 / 10 | 1/4, 1/3, 1/2 | 24.6 / 28.4 / 32.1 |

### Ranking remains open

No teacher or tokenizer is frozen by E1/E2a. For each teacher, change the candidate ranking only on a matched common-base student result with held-out byte-normalized loss/answer BPB and source-grounded correctness, no ASCII/EOT or factual regression, and measured N64 completed-answer latency for cost ties. Gemma4 and Xing4.0 need a build-lane implementation of teacher-conditioned BPE from the teacher's fit_v3 tokenization before their own C4/C8/C16 comparison can enter that ranking.

The existing teacher-pretokenizer experiment `experiments/teacher_transfer_v1/precision_runtime_20261101/lineage_ascii_v2/large_bpe_eval.py::train_tokenizer` also does not cover these two: it rejects any tokenizer with a non-null normalizer (Gemma4) and only loads HF `Tokenizer` JSON (Xing4.0 is SentencePiece ModelProto). It trains using the teacher pretokenizer rather than the requested teacher-tokenized fit sequence, so it is not treated as the missing conditioned-BPE build.

## N64 cost row per candidate tokenizer (t64-tok-sonnet, {{dt}}; t-train.8 x b-7bk.5; script `n64_cost_rows.py`)

Student: d_model 512, rank-128 untied head, streamed input rows (272 B/token: i4 plus eight Q0.15 scales) and head B (V x 64.5 B) + A (33,024 B), per `g3_champ16k_runtime_v1/EXPORT_ABI.md`. Tier placement is `codesign/rdram_placer` `optimize.solve` (HiGHS, deterministic) over: core residual pinned at the 16K champion's sampled RDRAM high-water 7,583,224 B minus its 4V logits, logits 4V pinned in RDRAM, policy limit 7,597,480 B, cart 58,720,256 B; objects embed rows, head A, head B, token offsets (8 B/token touched), token pool (mean piece length/token). Prompt-side merges (8 B each) and byte_ids (512 B) are cart-only per the visitor ledger (`MOVE:cart-sdram`), listed for cart size, not placed. Gemma4/Xing4.0 rows use the rebuilt, receipted tokenizers above (the earlier 8,746/8,210-token files were discarded).

Labels: **M** = counted from the tokenizer.json (vocab, merges, pool bytes); **C** = computed from the ABI formulas; **SIM** = pi_v2 law (53.862 ms/MiB, SIM-CALIBRATED, 57.967 + 2.407765 x B ticks at 46.875 MHz); **PROJ** = placement over a sampled high-water, not a worst-case proof and not measured on the console. No row is a physical measurement.

| Candidate | Vocab (M) | Merges (M) | Pool B (M) | Cart prompt tables B (C) | Embed rows B (C) | Head A+B B (C) | RDRAM free after logits B (PROJ) | Placer RDRAM-resident (PROJ) | Unembed stream ms/token (SIM) | Detok lookup ms/token (SIM) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| P16 (current) | 16,384 | 16,119 | 100,721 | 129,464 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |
| I12 | 12,288 | 12,023 | 72,712 | 96,696 | 3,342,336 | 825,600 | 30,640 | none | 42.41 | 0.0032 |
| Nemotron3.5-4096 | 4,096 | 5,913 | 21,550 | 47,816 | 1,114,112 | 297,216 | 63,408 | head_a, tok_offsets | 15.27 | 0.0032 |
| Nemotron3.5-8192 | 8,192 | 13,500 | 47,926 | 108,512 | 2,228,224 | 561,408 | 47,024 | head_a | 28.84 | 0.0032 |
| Nemotron3.5-16384 | 16,384 | 30,495 | 102,169 | 244,472 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |
| LFM2.5-4096 | 4,096 | 5,735 | 21,531 | 46,392 | 1,114,112 | 297,216 | 63,408 | head_a, tok_offsets | 15.27 | 0.0032 |
| LFM2.5-8192 | 8,192 | 13,080 | 47,721 | 105,152 | 2,228,224 | 561,408 | 47,024 | head_a | 28.84 | 0.0032 |
| LFM2.5-16384 | 16,384 | 29,756 | 101,732 | 238,560 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |
| Qwen3.6-4096 | 4,096 | 3,831 | 22,039 | 31,160 | 1,114,112 | 297,216 | 63,408 | head_a, tok_offsets | 15.27 | 0.0032 |
| Qwen3.6-8192 | 8,192 | 7,927 | 49,006 | 63,928 | 2,228,224 | 561,408 | 47,024 | head_a | 28.84 | 0.0032 |
| Qwen3.6-16384 | 16,384 | 16,119 | 104,033 | 129,464 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |
| Ling3.0-4096 | 4,096 | 3,831 | 22,173 | 31,160 | 1,114,112 | 297,216 | 63,408 | head_a, tok_offsets | 15.27 | 0.0032 |
| Ling3.0-8192 | 8,192 | 7,927 | 49,317 | 63,928 | 2,228,224 | 561,408 | 47,024 | head_a | 28.84 | 0.0032 |
| Ling3.0-16384 | 16,384 | 16,119 | 104,740 | 129,464 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |
| Granite4.1-4096 | 4,096 | 3,831 | 21,768 | 31,160 | 1,114,112 | 297,216 | 63,408 | head_a, tok_offsets | 15.27 | 0.0032 |
| Granite4.1-8192 | 8,192 | 7,927 | 48,416 | 63,928 | 2,228,224 | 561,408 | 47,024 | head_a | 28.84 | 0.0032 |
| Granite4.1-16384 | 16,384 | 16,119 | 102,925 | 129,464 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |
| Mellum2-4096 | 4,096 | 3,831 | 22,032 | 31,160 | 1,114,112 | 297,216 | 63,408 | head_a, tok_offsets | 15.27 | 0.0032 |
| Mellum2-8192 | 8,192 | 7,927 | 49,215 | 63,928 | 2,228,224 | 561,408 | 47,024 | head_a | 28.84 | 0.0032 |
| Mellum2-16384 | 16,384 | 16,119 | 105,037 | 129,464 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |
| Gemma4-TC4096 | 4,096 | 3,831 | 20,050 | 31,160 | 1,114,112 | 297,216 | 63,408 | head_a, tok_offsets | 15.27 | 0.0032 |
| Gemma4-TC8192 | 8,192 | 7,927 | 46,233 | 63,928 | 2,228,224 | 561,408 | 47,024 | head_a | 28.84 | 0.0032 |
| Gemma4-TC16384 | 16,384 | 16,119 | 101,920 | 129,464 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |
| Xing4.0-TC4096 | 4,096 | 3,831 | 20,042 | 31,160 | 1,114,112 | 297,216 | 63,408 | head_a, tok_offsets | 15.27 | 0.0032 |
| Xing4.0-TC8192 | 8,192 | 7,927 | 46,166 | 63,928 | 2,228,224 | 561,408 | 47,024 | head_a | 28.84 | 0.0032 |
| Xing4.0-TC16384 | 16,384 | 16,119 | 101,639 | 129,464 | 4,456,448 | 1,089,792 | 14,256 | none | 55.98 | 0.0032 |

Reading (all PROJ unless stated):
- **No candidate fits the RDRAM-resident core.** Full residency of embed rows + head + token tables needs 1.45 MB at 4K, 2.87 MB at 8K, 5.71 MB at 16K (C); the free RDRAM beside the 16K champion is 14,256 B. Every candidate streams embed rows and head B over PI; the placer pulls only head A (33 KB) at 8K and head A + token offsets at 4K into RDRAM.
- **PI per generated token is set by vocab alone** (head B V x 64.5 B): 16K = 55.98 ms, 12K = 42.41, 8K = 28.84 (27.16 with head A resident), 4K = 15.27 (13.59 with head A and offsets resident). Detokenize lookup is 0.003 ms and never decides a choice. Pool, merge and offset size differences across teachers at the same vocab are under 5 KB and cost nothing material.
- **Head stream per E0 byte** (ms/token over bytes/token, placer ms; SIM): P16 14.47, Gemma4/Xing4.0 TC16 14.62, I12 11.30, TC8 7.63, TC4 4.22. At equal vocab the teacher-conditioned tokenizers cost the same PI as P16 and compress about 1% worse; smaller vocabs cut PI per byte sharply but lengthen the sequence (attention and layer time, not modelled here).
- Not covered: SuperBPE (S16) tables, KV/attention time vs sequence length, and whether the champion's tokenizer tables are already cart-resident in the final ROM (assumed, per the visitor ledger).
