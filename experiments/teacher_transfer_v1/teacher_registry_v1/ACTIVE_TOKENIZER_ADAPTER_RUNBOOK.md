# Tensor64 — Active Teacher Tokenizer Customization and Distillation Adapter Runbook

**Version:** 2026-11-02, expanded owner selection afternoon Pacific. **CURRENT ACTIVE TEACHERS: SIX (NEMOTRON 3.5, QWEN3.6, LING TINY, JETBRAINS MELLUM2 INSTRUCT, GEMMA4 26B-A4B, XING4.0 29B-A4B). GROOT IS INVESTIGATED/PARKED AND EXCLUDED FROM FURTHER ANALYSIS.** Four original individually selected ASCII16K student tokenizers and matching native first-hop adapters remain historical/verifiable, including Groot. Three additional distinct optimized ASCII16K research student tokenizers and **complete structural static first-hop maps across all 491,520 native output IDs** are independently verified. These are NOT qualified conditional teacher-probability adapters; EOS/EOT semantics, trained student embeddings and output heads remain pending. Never substitute frozen Ultra as an active student tokenizer.
**Home:** Tensor64 `experiments/teacher_transfer_v1/teacher_registry_v1/`.
**Paperclip organizational root:** [SCO-396](https://Scotts-Mac-Pro.local/SCO/issues/SCO-396), native document key `tensor64-teacher-model-registry`. Historical model/teacher issues: SCO-301, SCO-413, SCO-414.
**This runbook is the current operational index**, under the owner-directed `TEACHER_MODEL_REGISTRY.md`. Historical studies are evidence, not competing active model lists.

## 0. Current owner native runtime + UTF-8 requirement (supersedes historical ASCII-only and length assumptions)

**HARD RULE: N64 runs only the student tokenizer** and its own trained 16,384-ID embedding/output head. **ZERO extra N64 runtime weight translating tokenizers.** Source teacher vocab, original teacher tokenizer, teacher-ID-to-student bridge, learned translator/projection matrices, full-output-ID maps, teacher normalization/EOS/EOT interfaces, on-console teacher-to-student conversion or host-assisted token translation are **for off-console teacher scoring/student training only**. The selected student alone encodes UTF-8 text into its OWN student IDs and directly decodes generated IDs to UTF-8 bytes. Its own direct input-tokenizer code/lexicon has a nonzero hardware resource cost and must be counted, but no extra teacher/adapter module can be needed to run it. See [owner requirements](../../../docs/USER_REQUIREMENTS.md) and [N64 ABI hard requirement](../tokenizer_lab_v1/ON_DEVICE_TOKENIZER_ABI.md). A manifest validator now rejects forbidden translators, teacher vocab and missing actual physical evidence; **no deployed production N64 manifest has passed it yet**.

**English-prioritized UTF-8 instead of ASCII-only text:** the 256 ByteLevel bases already provide lossless Unicode for each old ASCII-merged student. Those original SHA-pinned artifacts are historical research baselines and remain unchanged. For future student-tokenizer optimization, allow useful learned UTF-8 punctuation, math, accents, etc. within the fixed 16,126 learned slots, subject to data value/roundtrip and evaluation; no automatic CJK-heavy pieces. **Max-token cap is optional, not a fixed 16-byte mandate.** Compare 16/24/32/48/uncapped on model+tokenizer memory, input encoding/response length and physical N64 costs. A strict original teacher merge subset is attractive but **not mathematically guaranteed to produce ≥ teacher tokens** in standalone student inference: independent HF BPE counterexample gives teacher `abc` as `ab|c` while a source-order-closed subset gives `abc` as one token. A teacher-boundary-refinement oracle needing the original teacher tokenizer at runtime is NOT a legal N64 solution.

**New self-authored domain curriculum executed on WRX CPU:** 96 source-pinned diagnostic question/illustrative response pairs over 12 Tensor64 and general English topic families, 21 UTF-8 non-ASCII text examples, 16,132 raw UTF-8 bytes. All six selected students + four Mellum alternatives independently passed exact Unicode roundtrip on all 96. Student tokens: Nemotron **4,091**, Ling **4,168**, Qwen **4,179**, Xing **4,215**, Gemma **4,239**, original Mellum **4,257**; all Mellum native-merge variants **4,444**. These samples are **not a rights-cleared LM training curriculum or independent teacher-quality lockbox**, and the illustrative answers are not independently fact-checked. See [UTF-8 diagnostic curriculum and source-role limits](../tokenizer_lab_v1/TENSOR64_UTF8_CURRICULUM_README.md); the source panel and results must be SHA-verified before reuse. No GPU/inference was used for this curriculum.

## 0. SIX active new student tokenizer research tracks, original four source artifacts retained

**Do not stop at the older three first-pass pretokenizer studies below.** The independently validated original **FOUR completed new 16K student tokenizers** are indexed by immutable results below. **Six active teachers: Nemotron, Qwen3.6, Ling plus new Mellum2, Gemma4 and Xing4.0.** Only Groot is excluded from any new teacher-specific work. The original four artifacts are historically preserved, including Groot, and the three expanded students have separate new verified hashes:

`experiments/teacher_transfer_v1/precision_runtime_20261102/selected_per_teacher_students_v1/RESULTS.md`

| Current new optimized student | Model-specific selected optimizer | Private student token SHA256 (prefix) | Native original source head → own new student |
| --- | --- | --- | --- |
| Nemotron | Native teacher-emitted-piece-trained BPE v2 | `e9557e6aec7aa11b…` | 131,072 original output IDs; 313 student IDs with no one-token inbound |
| Groot (**PARKED; preserve only**) | Source-weighted teacher merge dependency closure v1 | `8c24ad57ada7266a…` | 248,320 original output IDs; zero student IDs without one-token inbound |
| Qwen3.6 | Separately broad-web-weighted teacher merge closure v1 | `52f9e8fdf685489f…` | 248,320 source IDs; zero student IDs without one-token inbound |
| Ling | Separately compact-domain-weighted teacher merge closure v1 | `00ae7fd36781616d…` | 157,184 source IDs; zero student IDs without one-token inbound |

### Three NEW independently optimized active student tokenizers, executed 2026-11-02

**Current new-entrant source and accepted research outcomes:** `experiments/teacher_transfer_v1/precision_runtime_20261102/expanded_teachers_v1/{RESULTS.md,RESULTS.json,PLAN.md,train_students.py,verify_students.py}`. Independent verifier **THREE_NEW_ASCII16K_STUDENTS_INDEPENDENT_OK**. All NEW student JSONs remain private, EOS0/PAD1 + 256 ByteLevel bases + 16,126 learned ASCII-only merges. Source-only research on original 20,499/2,331 groupblocked DESIGN; reused web/Wikipedia evaluation is exploratory. No model weights, teacher native conditional logit distributions, **context-qualified full-head likelihood adapters** or student output-head training; structural all-native-ID first-hop maps now exist and were independently byte-verified.

| Additional ACTIVE source teacher | Native source output head | Selected new private student SHA256 | Web boundary C_s | Refined-encoder design-tune extra token cost |
| --- | ---: | --- | ---: | ---: |
| JetBrains Mellum2-12B-A2.5B-Instruct | 98,304 | cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582 | 88.3804% | 1.65% |
| Google Gemma4-26B-A4B | 262,144 | 993688f8b6d53832e2e81df5c2dd7f3c5976ecdf7736a977f2f14e3eb6235f83 | 87.4957% | 0.11% |
| Xing4.0-29B-A4B | 131,072 | 1a9c8a3cdeca1e20388ad1b205fe06f8e2ba7963dddfa9536b7f16d2c18553c2 | 90.5356% | 0.15% |

**Original teacher tokenizer semantics differ:** Mellum BPE digit split + ByteLevel trimmed offsets, no native CJK learned student pieces; Gemma BPE U+2581 whitespace Replace + ByteFallback; Xing native SentencePiece BPE normalizer with USER_DEFINED digit/newline **ordinary emitted bytes**. Do not use the old ByteLevel native-piece decoder blindly for Gemma or Xing. Model-specific original EOS, teacher control residuals, possible PAD, no-thinking support and real complete native logits must be qualified before mapping distribution to each student's new ID space.

**Owner's no-student-shorter question:** A independently encoded student need NOT satisfy N_student(text) >= N_teacher(text) for each text; only average ratio >1 is observed. Our conditional teacher-boundary-refined oracle runs each native original teacher tokenizer then independently tokenizes each source piece, guaranteeing nonshorter counts on byte-exact accepted examples, but is not a standalone hardware-efficient N64 tokenizer. Design-tune standalones fewer-than-teacher counts: Mellum16/2331, Gemma0/2331, Xing1/2270 accepted. Conditional refinement zero by construction; extra token cost above. Even monotone whole-text counts **cannot** guarantee zero teacher first-hop-unreachable IDs or exact probability; need conditional source-native continuation and full mass/EOS.

**Mellum Q8_0 staged and verified:** publisher revision ca884a3b27edd688fd942c982e6b622e76cc3514, 12,925,416,096 bytes and SHA273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2 on WRX F drive, not inference-loaded. JetBrains public May2026 training-content summary lists ~10.65T pretrain tokens and public component dataset types; **no full exact publicly re-downloadable original training dataset has been verified**. Gemma existing WRX Q4_K_S ~15.46GB; Xing publisher IQ4_NL ~20.1GB not staged. No new teacher model is runtime admitted simply from its quant size.

### Executed reusable WRX-native tokenizer design toolkit (CURRENT)

**Code and verified results:** [Tokenizer Lab README](../tokenizer_lab_v1/README.md) and [measured checkpoint](../tokenizer_lab_v1/RESULTS.md), Git **1d01da2f**; Mellum max-16 challenger preregistered in **d86487e1**. The reusable software layers are original HF ByteLevel/Gemma ByteFallback/Xing SentencePiece decoding, independently optimized 16K ASCII BPE, source SHA/design-role gates, complete 491,520 native source-output-ID to student-prefix structural bridges with explicit residual 16384, independent all-ID byte oracle, original 713-piece context audits, exact source-prefix normalization checks, bounded max-token-length experimental runner and cross-host native Windows test harness. Full per-ID maps, original 27K source texts and candidate tokenizer JSON remain private; aggregate receipts only in Git.

| New teacher | Original native output classes checked | Native classes in residual | New student ordinary IDs with no static one-hop inbound |
| --- | ---: | ---: | ---: |
| Mellum2 | 98,304 | 29 | 537 |
| Gemma4 | 262,144 | 24 | 360 |
| Xing4 | 131,072 | 24 | 382 |

**Context-fidelity warning:** Independent 713-document byte-level oracle has zero Mellum/Gemma emitted-prefix mismatches; Xing's 713 mismatches are exactly one SentencePiece injected leading space at each document start (149,929 other pieces exact). Preserve Xing document-start context and verify BOS/EOS rather than accepting the context-free structural map as literal conditional likelihood.

**Native WRX80 CPU experiment:** One predeclared Mellum max-16 ASCII16K challenger was newly trained as a tokenizer using Rust HF Tokenizers in an isolated Windows Python environment and verified by a separate full 2,331-document audit. Ordinary max token length fell from **48 to 15** bytes, teacher-boundary alignment from 89.24070% to 89.21339% (**−0.02731 percentage points**) and student tokens rose **0.02925%**; student-shorter-than-teacher documents fell **16→15**. Preregistered structural gate passed, not a student-weight quality claim; original Mellum student stays selected pending fresh model-quality testing. No paid inference.

**New teacher-native merge-graph ablation on WRX CPU, executed and independently verified:** [Six teacher comparative assessment](../tokenizer_lab_v1/SIX_TEACHER_COMPARISON_20261102.md), preregistration `MELLUM_MERGE_CHALLENGER_PREREG.md` Git **4432c4b7**. Unlike the selected Mellum V2 freshly trained BPE, the alternative retains 16,126 original teacher source-native BPE merges in exact source ancestry/rank order, with the original Mellum pretokenizer. Three fixed policies were scored; **frequency-weighted dependency closure** improved source-boundary C_s **+0.6814 pp** at **+1.5612% new student tokens**, and reduced student-shorter-than-teacher documents **16→0** on 2,331 DESIGN TUNE. On previously viewed web/wiki source panels +0.7170/+0.9619 pp structural alignment at +1.708/+2.077% token count. Source-native full 98,304 original output-ID first-hop coverage improved **537→0 missing ordinary student IDs**, native residual remains 29; no actual conditional likelihood computed. **New untrained alternative SHA `6e89bdf726ef7582a728ed9df938c29533f26b0ba62bb74c9cf8cf3c2b46c5a7`; original selected student remains `cd8250ba...` unchanged.** Do NOT automatically promote this novel structure as a trained-student win. Its source-weighted alternative is not yet confirmed on fresh rights-cleared/semantic-disjoint data or real BPB and N64 throughput. Full private tokenizers stay off Git/Paperclip.

**Later independently verified WRX-native Mellum capped/native+fast ablations (Nov 2):** Joint original-teacher-native merge closure with a 16-byte max raw piece SHA **898ef18e...** retained **zero first-hop gaps** and changed design C_s only **−0.00150 percentage points**, tokens **+0.002045%** compared with uncapped native source-merge BPE; its own independent byte/merge/source-group audit passed. The subsequent original-merge-identical **ByteLevel(no_regex)** variant SHA **b86adec9...** changed only student pretokenization, gained **1.8247× host WRX encoding throughput** while costing **−0.05443 pp** alignment and **+0.02284%** student tokens. All were preregistered and accepted independently on reused design tuning, not fresh lockbox or trained model outcomes; no selected student replaced. Big-endian N64 decoder-only vocabulary tables for the six selected students and three Mellum alternatives total **163,824–169,634 bytes** each, nine ID-byte source comparisons passed, with no encoder/N64 binary or physical timing. Code and source-only aggregates under [Tokenizer Lab v1](../tokenizer_lab_v1/RESULTS.md). Preserve all original research artifacts through November 30; no new inference reservation.

**Hardware gate:** GPU2 synthetic CUDA source-to-student mass test was **not launched**. Despite empty GPU2 VRAM and a free lease, the 24-hour driver gate found unreviewed `nvlddmkm` Event153 Level2 Windows record IDs **1310305 and 1307116**. Do not bypass or broaden exclusions. A separate source-scoped Windows CPU reference passed 9/9 full-native-head synthetic mass checks at three temperatures, zero student EOS/PAD, explicit nonzero residual. These are no real teacher logits or CUDA measurements. Review actual events and obtain existing hardware admission before the GPU test; GPU0 DeepSeek preserved.

**Private original source files** `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/selected_per_teacher_students_v1_run01/` as `<Model>_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json`. The exact four SHA strings, no-offload policy and adapter/embedding blueprint source IDs are machine-pinned in `TEACHER_MODELS.json` and checked by `validate_registry.py`.

**Passed independently**: `FOUR_SELECTED_STUDENTS_INDEPENDENT_OK`; `FOUR_OPTIMIZED_STUDENTS_NATIVE_ADAPTERS_INDEPENDENT_OK` for **784,896 original source head IDs**; `FOUR_OPTIONAL_STUDENT_INIT_BLUEPRINTS_INDEPENDENT_OK` for **four times 16,384 new input-row recipes**. Aggregate SHA chains:

- Four selected new students: `0519ae42d44dee7bbd27ce1b9058bac01428ad93d1896a1c9887e8290fccdf59`.
- Each original teacher native head → its new student static first-hop adapter: `b182e7a077b495cbf8286672ca4dcebb79a6457ac6ab5775a2beac8be24b7f09`.
- Optional input embedding donor-only map: `9e54dba49e47485988886c5a2f7c6a6dbb27d3158890db40577826644a40c703`.

**Scientific honesty:** These are **UNTRAINED new student tokenizer candidates**, and original 27K private-text research corpus is NOT approved student TRAIN data; no accepted **post-trained active-teacher** full-logit or new-student CE/KD/physical N64 quality result exists. Separate successful fully single-4090 quantized **Nemotron Base** receipts exist (IQ4_XS 17,849MiB peak; Q4_1 19,510MiB peak); they establish Base architecture fit, not accepted post-trained instruction-teacher soft targets. First-hop maps are not exact arbitrary canonical token probabilities. Original Ultra is a **historical control/optional input embedding donor**, not selected target. Final cross-method outcomes are exploratory because earlier web/Wikipedia diagnostics were seen before version 2. Get fresh source-family/semantic-clean heldout data before promotion. Do not reactivate retired Qwen3.8 or parked LFM2.5, and do not use CPU/multi-GPU offload.

**Next work order for all SIX active research teachers only:** (1) **QUALIFY** the already-built Mellum98K/Gemma262K/Xing131K structural full-ID maps for actual context-dependent source normalization, BOS/EOS/EOT and real full probability distributions; preserve original four historical maps; (2) source-cleared new student embeddings/head per active selected tokenizer, (3) verify each teacher's native stop/no-thinking/normalization and fully resident 24GiB **post-trained** fit/complete softmax, (4) general-case multi-native-token continuation and EOT/BPM/257-way controls, (5) matched CE/KD source-clean test and physical N64. **No one may declare the program complete by recommending frozen Ultra.**

**Executed independent Nemotron first-hop diagnostic, 2026-11-02:** See `precision_runtime_20261102/nemotron_firsthop_diagnostic_v1/RESULTS.json`. The 313 ordinary selected student IDs without a direct static one-hop route break down as **245 whose complete bytes do not prefix any single native output piece**, plus **68 that do prefix a native piece but are shadowed by the adapter's longest-student-prefix assignment**. Across the existing 713 strict-ASCII research-only documents, these IDs appeared **326 / 161,874 ordinary student token occurrences (0.201391%)**, with 129 distinct zero-first-hop IDs actually emitted. This is **not teacher posterior probability mass, exact token likelihood, a fresh lockbox or student training**. The source native tokenizer in the map is pinned to **Nemotron Base**, so verify original post-trained source tokenizer/output-ID and EOS parity before using it for active real-teacher KD. Do not force one-hop reachability as a hard constraint without measuring its tradeoff against compression, actual teacher softmax and general-case continuation likelihood.

## 1. Find the actual existing rules

Mac Pro canonical repo: `/Volumes/NVM/AI_Coding_Projects/Tensor64/`.

| Exact source path, relative to Tensor64 root | What it authorizes or requires |
| --- | --- |
| `AGENTS.md` and `docs/PORTFOLIO_LANES.md` | Model & Quality lane ownership, dirty-work/source-boundary preservation, no unqualified hardware model dispatch |
| `experiments/teacher_transfer_v1/precision_runtime_20261101/TOKENIZER_DISTILLATION_HANDOFF_20261101.md` **§3** | **ASCII policy** in detail: 16,384 IDs, EOS0/PAD1, exactly 256 ByteLevel single-byte bases plus 16,126 learned *raw-ASCII* merged pieces; no original teacher reindex |
| Same handoff **§4** | Vocabulary design choices: frozen Ultra, teacher-merge prefix/subsequence, corpus BPE, joint teacher-aware objective, Pareto/source-domain metrics |
| Same handoff **§5** | Teacher→student CE/SFT, next-byte events, BPM first-hop with residual, general-case BPE recursion, GOLD/ULD, stop/normalizer and source rules |
| `experiments/teacher_transfer_v1/precision_runtime_20261101/ascii16k_constrained_v1/README.md` and `run.py` | Executed original four ASCII-subsequence candidate builds; dependency closure, high-byte rejection, write-once tests |
| `experiments/teacher_transfer_v1/precision_runtime_20261101/lineage_ascii_v2/README.md` | SHA-pinned 27,000 ASCII research excerpts, 22,830 design, 1,670 web-domain diagnostic, 2,500 Wikipedia-family diagnostic; recorded source-group blocking |
| `experiments/teacher_transfer_v1/precision_runtime_20261101/lineage_ascii_v2/large_bpe_eval.py` and Lead's private result `large_bpe_eval_v2_run02_lead_patch1` | Generic BPE vs teacher-original-pretokenizer control, paired source-group diagnostics and bootstrap |
| `experiments/teacher_transfer_v1/precision_runtime_20261101/qwen36_ascii_alignment_v1/README.md` | Official Qwen3.6 and Groot exact ordinary-tokenizer identity (one geometry family), distinct model predictions |
| `experiments/teacher_transfer_v1/precision_runtime_20261102/active_teacher_ascii_v3/PLAN.md`, `train_and_compare.py`, `README.md` | **New executed** 3-family native-pretokenizer trained ASCII16K candidates + Ultra + archived BPE controls on matched diagnostics |
| `experiments/teacher_transfer_v1/precision_runtime_20261102/active_teacher_adapters_v1/PLAN.md`, `build_native_bridges.py`, `README.md` | **New executed** full-output-ID mapping for Nemotron/Groot-Qwen/Ling into Ultra and three untrained alternatives, synthetic mass and independent source-ID oracle |
| `experiments/teacher_transfer_v1/teacher_registry_v1/TEACHER_MODEL_REGISTRY.md` / `TEACHER_MODELS.json` | **Current active model roster**, retirement, fully resident single-GPU/no-offload admission and quality prerequisites |

To find rule sites without flooding the session:

```bash
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
rg -n 'ASCII-only|16,126|0x80|EOS|PAD|merge dependency|general-case|BPM' \
  experiments/teacher_transfer_v1/precision_runtime_20261101/TOKENIZER_DISTILLATION_HANDOFF_20261101.md
rg -l 'ASCII|ByteLevel|subtokenizer|adaptation' \
  experiments/teacher_transfer_v1/precision_runtime_2026110{1,2} --glob '*.md'
```

**Never infer that printable HF ByteLevel glyphs such as `Ġ` are international text:** they represent original bytes (space, etc). Inverse-decode the official 256-byte alphabet to classify *raw bytes*. Keep all 256 bases for Unicode UTF-8 fallback; reject any learned merged piece with a decoded raw byte >=0x80. Applying this rule to existing trained Ultra's IDs in-place is prohibited; original frozen Ultra is an intentional grandfathered control.

## 2. What the new model-specific customization experiments found

Originally studied tokenizer families: **Nemotron 3.5 Lightning**, **Groot-19B and Qwen3.6-35B sharing an original BPE geometry**, and **Ling-3.0-tiny**. **Currently active teacher analysis is limited to Nemotron, Qwen3.6 and Ling; Groot is parked.** Qwen3.8 is retired; both LFM2.5 post-trained sizes are parked because no supported reasoning-off mode. Don't relaunch them.

All three **new untrained** original-pretokenizer 16K tokenizers were trained only on 22,830 original ASCII design excerpts, source/Unicode/EOS validated, then tested on both source-group diagnostic panels and 713 legacy excerpts.

| Teacher native source geometry | Frozen Ultra C_s on Web / Wikipedia | Best tested new teacher-pretokenizer BPE C_s | Outcome |
| --- | --- | --- | --- |
| **Nemotron** | 91.12% / 88.96% | 90.19% / 86.79% | New tokenizer loses; Nemotron 16K source-subsequence also lost to Ultra in prior studies |
| **Qwen3.6/Groot** | 89.30% / 87.49% | 89.29% / 86.37% | Native pretokenizer borrowed on new 16K BPE barely changes result; Wikipedia regression |
| **Ling Tiny** | 89.00% / 87.40% | 89.24% / 86.51% | Small web gain (+0.25 pp); Wikipedia regression (~-0.88 pp) |

Original new-candidate private aggregate SHA256 `fdd27aa3aecb4a8fb0700fb0239d684a717a2d5477285b6354ba07eec2bb8727`, independently validated. New source commit pre-outcome `3730ecaf`. All three new students fail predeclared single-family and multi-teacher promotion gates. They are not a trained checkpoint.

The more illuminating **full-native-head first-hop mapping** results, independently checked for every source output ID (**2,146,304 source-head ID checks**), are:

| Native original teacher | Source head entries | Native output ID count assigned to explicit residual by default | Frozen Ultra ordinary IDs with no one-teacher-token first-hop route | Untrained 16K candidates' zero-inbound range |
| --- | ---: | ---: | ---: | ---: |
| Nemotron | 131,072 | 1,000 | **0** | 848–858 |
| Groot/Qwen3.6 | 248,320 | 276 | **175** | 732–734 |
| Ling | 157,184 | 293 | **122** | 508–510 |

Original source aggregate SHA256 `568ca9e9f2259c3c3a52b27974bc1547133d0470cc57c6666925bf18f58af8c1`, independent `INDEPENDENT_NATIVE_BRIDGE_MAPS_OK`. These are source token ID *counts*, **NOT posterior/residual probabilities**. A zero first-hop inbound student ID can still have nonzero exact probability under a multi-native-token teacher continuation. All native added control IDs, including candidate EOS IDs, remain explicitly **residual** until source-specific answer-end semantics are qualified; Ultra PAD1 must always receive zero probability.

**CURRENT OWNER DECISION:** develop **four distinct, optimized ASCII16K student-tokenizer candidates** for Nemotron, Groot, Qwen3.6 and Ling. Frozen Ultra is a **historical benchmark only**, not the answer. Original teacher BPE identity may be shared for Qwen3.6/Groot, but their *student objectives, candidate artifacts and later model-level optimization* must be separately evaluated. Negative first-pass pretokenizer results demand better candidate-specific optimization, not abandonment. New vocabulary IDs require fresh/transfer-initialized embedding/output weights and source-qualified student training before actual use.

## 3. Advanced adaptation methods: what works, what remains research

| Adapter / mechanism | Which model and problem it solves | Correctness level / costs | Tensor64 status |
| --- | --- | --- | --- |
| **Teacher final-answer sequence CE/SFT** using **each model's separately optimized 16K student tokenizer** | All four active teachers; tokenize accepted final text with that candidate's own new IDs and matching new embedding/head. Frozen Ultra is only a comparison control | Exact observed answer string, cheap labels, loses teacher soft uncertainty; must strip unwanted thinking and stop correctly | Primary future comparison after candidate source/rights gate; **student weights for the new vocabularies are not trained** |
| **Next-byte events / Byte-Level Distillation (BLD)** | All, especially Qwen/Groot/Ling when token alignment diverges. Project full teacher next-byte distribution, optionally train a small auxiliary **256-way byte head** on student hidden states | Small, tokenizer-independent interface; not canonical Ultra token probability and auxiliary head must be evaluated/removed before N64 deployment | Byte-event projection and synthetic gradients exist; **BLD auxiliary-head on Ultra not trained** |
| **End-Of-Token (EOT) exact byte-interface distillation; Marginalize-It approximate** (Sept 2026) | For all active teachers, particularly when the BPE head is huge and the 16K student needs a low-width auxiliary byte target | Converts a source token probability distribution into a **257-event interface**: 256 possible next bytes plus a separate EOT event after each teacher token. In the paper this exactly preserves the distribution over source token-byte strings *with token-end markers* for a byte-based student; Marginalize-It is faster/approximate after the first byte. **It does not directly provide exact canonical Ultra16K token probabilities or justify adding an EOT ID to the fixed Ultra head.** | **Strong next research control**: add 257-way **training-only** auxiliary byte/EOT head, test source-native special/unknown residual at each prefix and teacher full softmax. No actual Tensor64 student training yet; source: [Marathe et al. 2026](https://arxiv.org/abs/2609.12303). |
| **Byte-Prefix Marginalization (BPM)** | **First preference for real soft-label KD**: teacher native full head → student's longest byte-prefix piece, plus explicit unknown residual; stop mapped separately | Source-head-complete and mass-preserving at first hop; source bytes matching a student piece may require further teacher tokens, so this is not automatically an exact target for arbitrary canonical student ID | **Static full-head maps and synthetic normalization PASS for all active teacher families**; **no accepted native full-logit run for these three active families under the no-offload rule** |
| **ICLR 2026 Phan/Khisti/Ullrich exact general-case BPE scoring** | For student tokens spanning several source teacher tokens, special canonicalization and first-hop unreachable IDs | Can provide rigorous exact likelihood via conditional native teacher forwards; higher computation. The efficient ordered-BPE-prefix case requires more than vocab overlap | Existing structural gate and toy conditional-path oracle, not full active model continuation |
| **Finite-State Transducer LM composition** (ICLR 2026) | Model probability on decoded bytes or canonical student text under arbitrary deterministic token transformations | General exact/approximate mapping framework; may be expensive due large path state; useful independent oracle | Research reference, not implemented for active full-logit sources |
| **TRL experimental GOLD/ULD** | Cross-family observed-text span alignment with unmatched distributions; suitable independent comparison to BPM | Re-encodes observed answers, merges split-token conditional probabilities, optional hybrid matched/unmatched loss. Not guaranteed the complete counterfactual student token distribution | Available framework; Tensor64 real teacher-vs-student comparison **not run** |
| **SeDi** (AAAI 2026) | Semantic and distribution-aware vocabulary/span alignment when byte-prefix tokenization is insufficient | Uses bipartite alignment, sliding-window re-encoding and entropy matching; implementation complexity | Research control, not implemented |
| **E-SCOT** (ICML 2026) | Low-overlap negative transfer, especially Ling/Qwen or domains where native token boundaries differ | Span-constrained sparse optimal transport + entropy-aware loss weights; may prevent misleading KD when weak alignment | Research control, not implemented |
| **Token Distillation / attention-aware new input embeddings** (ICLR 2026) | **Only if a new ASCII16K vocabulary eventually wins** and student needs new embedding/head initialization | Can initialize new token embeddings from old-token representations; still requires training and validation; does not preserve existing Ultra output-head identity | Deferred; current new candidate vocabulary gates failed |

Important citations: [BPM byte-prefix marginalization](https://arxiv.org/abs/2607.22334), [ICLR cross-tokenizer likelihood](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html), [ICLR transducing LMs](https://proceedings.iclr.cc/paper_files/paper/2026/hash/c2586b71fd150fb56952e253a9c551cc-Abstract-Conference.html), [ACL byte-level interface](https://aclanthology.org/2026.customnlp4u-1.9/), [Hugging Face GOLD](https://huggingface.co/docs/trl/gold_trainer), [AAAI SeDi](https://ojs.aaai.org/index.php/AAAI/article/view/40637), [ICML E-SCOT](https://proceedings.mlr.press/v306/liu26bw.html), [ICLR Token Distillation](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e3cd4c3748274cfde024873d4ae91600-Abstract-Conference.html). Published benchmark gains from these papers are **not** Tensor64 measurements.

### Source-specific rulebook for teacher probabilities

- **Nemotron 3.5:** head 131,072. Native config EOS2 and generation stop candidates [2,11] are **not automatically interchangeable**; candidate answer stop only after actual template/turn tests. The frozen Ultra vocab has **zero zero-inbound ordinary IDs** in a static one-hop map. Nemotron is best for structural match but still needs a quantized fully resident 24GiB model with reference quality.
- **Groot/Qwen3.6:** shared BPE geometry, head 248,320. Generation stop [248046,248044]; document/pad and assistant-turn ends require context differentiation. Original tokenizer has NFC normalization. Use one static geometry map, separate model-specific full-logit distributions, EOS and no-thinking prompts. Their first-hop map leaves **175** Ultra ordinary IDs without direct source token. A general-case continuation scorer is especially useful for these.
- **Ling Tiny:** head 157,184, native EOS156895/PAD156892. Original NFC normalization and distinct pretokenizer. First-hop static reachability leaves **122** Ultra ordinary IDs without direct source output. Consider BLD auxiliary-byte head or span-aware GOLD/E-SCOT control alongside BPM. Ling's small model is an attractive first fully resident teacher-quality test, but no current real source probability receipt exists.
- **Do not reintroduce parked LFM2.5 or Qwen3.8** via a shortcut. Archived LFM2.5 BF16/Q8 660-row full-logit scores, 24 gold mismatches and older LFM2 65K experiments can inform algorithms but are not active teacher evidence.

## 4. Execution order for a real teacher adapter

1. **Check authority and hardware** against `TEACHER_MODEL_REGISTRY.md` and SCO-396. The owner requires a single fully resident WRX RTX4090/RTX3090, **all weights/layers/experts and output head in that GPU's VRAM**, no CPU or dual-GPU offload. Positive *measured* runtime headroom is required, but its exact quantity may vary. Existing WHEA/nvlddmkm, PAUSE, SC64, power/temp, host RAM and CAS lease protections cannot be bypassed. Physical GPU occupancy is authoritative when the legacy lease file is stale.
2. **Pin original model file and output-head identity** (current official revision, GGUF/Safetensors SHA, exact quant, native tokenizer SHA, native EOS/assistant turn and pad, no-thinking chat template, teacher normalization and text-only mode). Do not equate original teacher/output IDs with student IDs.
3. **Run source-aligned CE baseline for EACH optimized student tokenizer**, with separately initialized/teacher-token-composed embeddings/output head and matched training budget. Frozen Ultra remains a historical control only. Avoid source contamination; C1 is scoring-only and 27K private research panels are not approved student TRAIN material.
4. **Collect full teacher native logits** on a source-qualified scoring subset with verified matching raw decoded-byte prefix, no thinking-trace pollution, complete native output including all special and orphan IDs, and quantization fidelity reference. Never normalize only top-K results.
5. **Apply static BPM map**, verify native mass closure, native-source special residual and Ultra PAD1 zero. Map native assistant-turn EOS to Ultra EOS0 only with a source-specific test and explicit configuration; stop semantics are **not** safely resolved by the CPU map.
6. **Measure mismatch and exactness:** rank residual probability and source byte-event mass, compare BPM against a small rigorous general-case conditional scorer on selected difficult split tokens; classify whitespace/start/prefix/unknown. Compare GOLD/ULD and auxiliary-byte BLD only after matched source targets exist.
7. **On-policy/CE+KD experiment** only with legally/use-authorized, source-family-clean TRAIN/validation/lockbox and preregistered equal-budget CE baseline. Compare independent teacher model quality, student BPB, EOS/repetition/coherence and physical N64 rate; never treat a geometry score as a KD win.
8. **Write a separate versioned receipt** with source IDs/hashes and evidence type. Change canonical registry statuses only after a complete accepted fit, real model-quality, then student-benefit test. No duplicate task owners, standing model seats, or paid inference.

## 5. Reproduce new CPU experiments

Mac Pro existing research venv:

```bash
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
PY=/Volumes/NVM/Tensor64-Private/working/t64-corpus/acquisition_20261013/.venv/bin/python
BASE=/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022

# Original candidate trainer, only design split as input (22,830)
$PY experiments/teacher_transfer_v1/precision_runtime_20261102/active_teacher_ascii_v3/train_and_compare.py --out "$BASE/active_teacher_ascii_v3_runXX"
$PY experiments/teacher_transfer_v1/precision_runtime_20261102/active_teacher_ascii_v3/verify_results.py --dir "$BASE/active_teacher_ascii_v3_runXX"

# Static original-native-head mapping of 3 teacher tokenizers x 4 students
$PY experiments/teacher_transfer_v1/precision_runtime_20261102/active_teacher_adapters_v1/build_native_bridges.py --out "$BASE/active_teacher_adapters_v1_runXX"
$PY experiments/teacher_transfer_v1/precision_runtime_20261102/active_teacher_adapters_v1/verify_full_maps.py --dir "$BASE/active_teacher_adapters_v1_runXX"
```

Those `runXX` directories must be **new**, never overwrite old receipts. `verify_results.py` and `verify_full_maps.py` have version-pinned SHA expectations for the executed v3 and v1 runs; a genuinely new result needs a correspondingly versioned verifier with explicit new expected SHA, not a relaxed hash gate. Never copy private tokenizer JSON, text, source IDs, private logits or large source files into Git or Paperclip. Only safe aggregated results, source code and SHA receipts belong there. Retain original files through at least 2026-11-30.

## 6. Immediate interpretation

**CURRENT OWNER REQUIREMENT (supersedes frozen-only recommendation):** deliver optimized, separate Nemotron/Groot/Qwen3.6/Ling student tokenizers, not Ultra as the only target. First-pass teacher-pretokenizer BPE variants failed their old structural gates, so use teacher-conditioned vocabulary reallocation, dependency-aware merge selection, design-only objective tuning and independent diagnostic tests. Frozen Ultra remains a **historical comparator**. Real teacher-specific logit/BPE continuation, full-model VRAM admission and equal-budget source-authorized student training remain necessary for deployment. No use of free 4090 just to perform CPU-only merge optimization; no inference load without current host policy approval.

The high-value next pair of teacher experiments is **Ling (likely easiest FP8 one-card qualification)** and **Groot Q4/full residency**, with Nemotron constrained by acceptable low-bit quality and Qwen3.6 by large-model memory. This is an engineering scheduling hypothesis, not an accepted model ranking.
