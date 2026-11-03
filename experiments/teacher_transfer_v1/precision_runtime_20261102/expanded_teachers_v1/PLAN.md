# Three NEW teacher-conditioned student tokenizers: design-only round v1

**Frozen before outputs:** November 2, 2026; existing SCO-396 Mission, not a new Lead. Existing active Nemotron, Qwen3.6 and Ling stay active; Groot remains parked. Add Mellum2-12B-A2.5B-Instruct, Gemma4-26B-A4B and Xing4.0-29B-A4B as additional *research* candidates only. Their original model weights, normalization and output IDs remain unchanged. No GPU, standing inference or paid service admitted by research status.

## Source identities and distinct architecture caveats

Original official tokenizers are privately staged at `/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_expansion_20261102/`. Their native tokenizer files are SHA-pinned by `SOURCE_PROBE.json` after a 713 strict-ASCII source-only check. Mellum native BPE uses digit splitter + ByteLevel, with trimmed offsets: recover its exact per-token emitted ASCII from independent single-token byte decoding. Gemma BPE uses U+2581 space-normalization, Split pretokenizer and ByteFallback: use exact original text offsets, never interpret its Unicode pieces as ByteLevel glyphs. Xing original is SentencePiece BPE with an identity normalizer, dummy-prefix, 256 byte symbols and custom HF tokenizer wrapper; use the official compiled SentencePiece API/immutable token span offsets without executing original remote Python. All three have separately validated exact roundtrip on existing 713 research-only ASCII texts.

## Hypothesis, design data, objective and constraints

Create a **different untrained 16,384-ID ASCII-only ByteLevel BPE** for *each* original teacher, EOS0, PAD1, all 256 byte bases, exactly 16,126 learned BPE merges whose decoded raw bytes contain only 0x00..0x7F. Preserve teacher original model/tokenizer, Unicode byte roundtrips on student and fixed EOS/PAD. No old trained Ultra head assigned to new vocab IDs. No source-native control tokens may be included as student ordinary learned pieces.

Reuse the original design-only 22,830 ASCII research documents, split by the already frozen group-based 20,499 train / 2,331 tune. From design train only, deterministic HMAC/hash-based row sample where SHA(doc hash) mod 3 = 0; limit to 96 native teacher-emitted exact ASCII byte spans per row via deterministic per-document sample; reject any source tokenization that cannot be byte-exactly reconstructed, and report source exclusions. Reweight only existing design-source families FineWeb/DCLM/Cosmopedia/FineMath:
- Mellum2: [1.5,1.4,0.9,0.6], general English rather than programming-heavy.
- Gemma4: [1.0,1.1,1.2,0.9], balanced language and educational.
- Xing4: [1.3,1.2,1.0,0.7], constrain overrepresentation of code/math.
Replicate with max(1, round(2*weight)).

Train each independently in two **predeclared** HF ByteLevel BPE profiles: `use_regex=False` and `True`. Each uses min frequency 2 and initial exact ByteLevel 256-byte alphabet. All source-teacher tokens become separate training examples, not concatenated into full documents; BPE training never crosses a teacher-emitted piece boundary, but whole-document **student inference may still cross** teacher boundaries. Verify exactly 16K, full merge-graph closure, no learned non-ASCII raw byte, all required byte roundtrip fixtures.

Select profile only by the existing 2,331 group-blocked design-tune texts, using the same historical objective `C_s + 0.25*(bytes/student-token relative to historical Ultra - 1)`. Also report actual student/teacher token count ratio, frequency that student uses *fewer* tokens than the native teacher per document, and teacher-end coverage `C_t`. Treat a lower student count as a hypothesis for a different refinement-constrained tokenizer, **not automatically proof of invalidity**. Freeze selections before reading any previous 1,670 web-domain, 2,500 Wikipedia-family or 713 legacy diagnostic outcomes. Those sets were already viewed in earlier rounds: any result is **exploratory**, never fresh confirmation.

## Counterfactual monotonic/refinement experiment

A proposed strict inequality `N_student(text) >= N_teacher(text)` can be guaranteed for a specific text only by splitting each *actual teacher-tokenized* piece into >=1 student pieces, with source normalization/control handling. This requires implementing the source tokenizer at student-runtime inference, which could be impractical on physical N64. An independently encoded constrained student BPE subset of the teacher's merge rules is only guaranteed monotone under additional conditions (identical preprocessing, additive original prefix merges, no intervening merge-order effects, no native special controls); an arbitrary dependency-closed merge **subsequence**, a different ByteLevel BPE, or a SentencePiece conversion does not prove universal monotonicity. Even refinement does not imply every student ID has a single first-hop teacher output: suffix pieces can occur only after other source pieces.

The experiment reports corpus inequality violations with confidence limits, and optionally constructs a **teacher-boundary-refined diagnostic encoding** by running each original native tokenizer then encoding its individual emitted pieces with the new student vocabulary, verifying exact bytes and N_student >= N_teacher for every accepted sampled text. This is a conditional **oracle/upper bound**, not a deployable standalone N64 tokenizer unless source-tokenizer runtime is solved. Measure its extra token cost.

## Decision/rights/hardware gates

All these are **untrained research tokenizers**; no source-clean language-model embedding/output-head training or real native teacher logits is authorized. The reused 27K text corpus has role `private_research_only_release_unreviewed`; C1 is scoring only; evaluation contamination and fresh source-family/semantic-disjoint acceptance remain open. Quantization downloads may be staged privately without starting inference or reserving GPUs; require actual one-card full residency, BF16 fidelity, source-native EOS, no-thinking and stable complete output-head scoring before any teacher is promoted to admitted production soft labels. Preserve write-once originals through 2026-11-30. Put only aggregate receipts/code and hashes in Git/Paperclip, not full new tokenizer JSONs, per-row IDs, native logits, raw text or weights.

Retain the three new teacher/student comparisons independently, do not merge with retired Qwen3.8 or parked Groot/LFM2.5. Verification scripts must distinguish completion of tokenizer design from model-quality evidence.
