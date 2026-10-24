# Tensor64 tokenizer v3, turn 10: real 8K/12K/16K artifacts admitted

**2026-10-24 | Lane M, Models & Quality | analysis/drafts only.** Repository inspected read-only at HEAD bf88fda3df261659025bf1f905d390f1c57c9446. No repo files changed, no commits, no model weights, private training/heldout text, GPU, WRX80 or N64 touched. CPU testing used only **already-existing project tokenizer JSONs** on fabricated English/Unicode literals. Draft code/receipts are all under the user-specified z-agent task directory.

## Executive decision

**Keep Qwen-derived 16K as a conditional student-vocabulary challenger, not a frozen winner.** The main correction to turn 9 is that it confused absence from *tracked Git paths* with absence of the actual tokenizer artifact. A current co-design review explicitly identified the existing 16K Qwen-derived tokenizer and verified its SHA. Following that exact path revealed **real fresh Qwen8K, Qwen12K and Qwen16K tokenizer.json files**, plus first-piece projection files. The three tokenizers were loaded read-only and tested with an existing HF tokenizer runtime on synthetic strings; **17/17 CPU tests passed**. This closes the artifact-availability admission step, but not the matched student-quality or hardware selection step.

### Source files and exact SHA-256 fingerprints

| Role | Vocabulary IDs | SHA-256 of actual tokenizer.json bytes |
|---|---:|---|
| Historical frozen8K CE/compatibility anchor, Git tracked | 8,192 | 1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66 |
| Fresh Qwen-derived 8K matched builder-family control | 8,192 | 349c13e4a1e43d990416b5051eb938fc84954ea8cc4eb7687b04485e780904cc |
| Qwen-derived 12K contender | 12,288 | f9dfeb3c0395198d51202312fca78744ac3056cfb138af46036dad471e17ba5e |
| Qwen-derived 16K contender | 16,384 | 69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a |

Historical source: experiments/t64_quality/tokenizer.json in the canonical Tensor64 repo. The other three are in the existing, separately referenced project asset directory:
    
/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_landscape_20261023/tokenizer_design_v1/

with exact filenames t64_qwen_mix_8192.tokenizer.json, t64_qwen_mix_12288.tokenizer.json and t64_qwen_mix_16384.tokenizer.json. The 16K hash agrees with docs/research_notes/2026-10-24_q16_head16k_prereg_review_v1.md and the earlier Q16_KD_PREREG_FINAL.md preregistration packet. The 12K/fresh8K file SHA values were reverified directly, not guessed.

**Important scope correction:** turn 9's two 64-entry tracked tokenizers are test fixtures, not any of these candidates. No claim was made about the existence of real 12K/16K trained student checkpoints.

## 1. Material earlier mistakes and newly discovered assumptions

**(A) Missing-artifact conclusion:** Prior turns searched the tracked repository and reported that 12K/16K were not available. That was not the right evidence boundary for a project that keeps tokenizer research exports outside Git. Once the exact documented project path was consulted, both actual candidates existed. The new high-value result is real candidate admission, not another synthetic tokenizer surrogate.

**(B) Historical 8K is not the matched fresh-8K control:** The frozen historical 8K uses a ByteLevel pretokenizer and no normalizer. The fresh Qwen8K/12K/16K files all use an NFC normalizer and a Sequence pretokenizer. Thus old8K vs Qwen16K changes preprocessing, vocabulary size and likely the tokenizer training corpus/recipe. To isolate vocabulary effects within the proposed Qwen-derived strategy, keep **fresh Qwen8K as the necessary same-builder-family control**, compare it to Qwen12K and Qwen16K, and separately report old8K as the practical historical anchor. Even same-family status is not proof that the three builder runs used identical training text. A builder/data SHA receipt must settle that.

**(C) The last report's JSON-hash advice remains valid but incomplete:** Every file's on-disk SHA differs from Tokenizer.to_str() SHA. For fresh Qwen8K/12K/16K, parsed JSON itself also looks different after runtime serialization because the source stores BPE merges as strings while HF tokenizers 0.23.2 renders the same merges as 2-element arrays. An initial overstrict test failed. The follow-up controlled inspection established **7,934/7,934**, **12,030/12,030**, and **16,126/16,126** BPE merges respectively agree in order and content when each runtime pair is joined with a space; replacing *only* that source representation yields exact equality of the remaining parsed JSON structure. This is a demonstrated representation conversion under this runtime, not proven semantic drift. Freeze original file bytes, runtime version and encoding probe results separately. Do not silently require raw parsed JSON equality from two different serializer layouts or equate source and runtime SHAs.

**(D) No normalization neutrality:** Historical old8K has no internal NFC normalization while Qwen-family candidates have it. The task-local cross-vocabulary scoring draft canonicalized each complete text document to NFC *before* any tokenizer, yielding the same canonical byte stream. Source raw bytes and NFC bytes must stay separately hashed and documented. If evaluation requires exact raw bytes, register an independently versioned raw-text policy instead.

**(E) Token compression is not model quality:** Tokenizers can pass special-token, byte-roundtrip, Unicode and capacity checks without any student weights existing. The 16K candidate's token savings relative to 12K under a tiny constructed text set cannot be converted into a student quality effect, teacher KL, decode bytes/sec or physical N64 RAM/PI latency.

## 2. Tests actually executed

Task-local script: turn-10.real_candidate_admission.py.
Receipt: turn-10.real_candidate_receipt.json.
Execution: existing Mac Pro tokenizer Python virtualenv, Python -B, bytecode writing disabled; **17 tests passing, zero failures/errors**.

The tests load the four actual files; verify exact IDs and source SHAs (8K and prior-known 16K), fresh8K differs from frozen8K, all vocabulary counts (8,192/8,192/12,288/16,384), BOS/EOS=0 and PAD=1, normalize and verify JSON BPE-merge representation roundtrips, NFC-canonical decode equality for ordinary English, decomposed Unicode, emojis, numbers and CRLF, fail closed on literal EOS target, oversize grapheme, nonidentical source/canonical normalization, and accept every candidate under both common grapheme-byte and semantic-lookback span partitions with a 256 text-token cap and **no candidate-specific dropped text**. The final arithmetic mock confirms that a constructed constant bits/byte target remains constant despite different token counts. It does **not** evaluate teacher or student model likelihood.

### Synthetic compression/segmentation control

The common **13 fabricated public-literal documents**, including the prior adversarial grapheme samples and short invented dialogue, total **14,269 NFC-canonical UTF-8 bytes** in either policy. These numbers are **not representative production BPT measurements**.

| Real tokenizer | Greedy UAX29: tokens | Greedy bytes/token | Semantic lookback: tokens | Semantic bytes/token |
|---|---:|---:|---:|---:|
| Historical frozen8K | 6,228 | 2.2911 | 6,189 | 2.3055 |
| Fresh Qwen8K | 6,443 | 2.2147 | 6,399 | 2.2299 |
| Qwen12K | 5,914 | 2.4127 | 5,868 | 2.4317 |
| Qwen16K | 5,833 | 2.4463 | 5,787 | 2.4657 |

**Concrete bounded inference:** in the greedy policy Qwen16K uses **81 fewer token targets than Qwen12K**, only **1.37% fewer**, on these artificial text documents. Relative to fresh Qwen8K, 12K uses ~8.21% fewer tokens and 16K ~9.47% fewer. The comparison says nothing about student quality or speed. The semantic-lookback policy also changes total token counts even on identical raw/canonical bytes: **82 greedy windows vs 86 semantic windows**, reinforcing the turn-9 requirement to preregister a primary reset policy and treat the alternate as sensitivity.

The only *real* thing tested is tokenizer behavior; no model logits, checkpoint, loss or hardware throughput appeared anywhere in these measurements.

## 3. Actionable experimental design after this admission

**Stage 0, trusted CPU source freeze:** Registration by t64-training should use exact tokenizer.json on-disk SHAs above, script/runtime/source-builder SHA, BOS/EOS and normalizer, actual tokenizer builder training-sample and mixture SHA and approved train/heldout original-document manifests. A shared tokenizer family does not establish same training data. For Q16, existing Q16_KD_PREREG_FINAL.md expressly reports **selected Q16 training export and all-training-source disjointness still blocked**, as well as absence of a real scored sealed Q16 checkpoint. This task did not attempt to solve either by accessing private corpora.

**Stage 1, lean vocabulary CE quality screen:** Compare **fresh Qwen8K vs Qwen12K vs Qwen16K** on exactly the same source-document UTF-8 training bytes and order, with one declared primary byte budget and documented actual model-token/optimizer/GPU costs. Preserve historical frozen8K as independent compatibility control. Keep student body, optimizer, CE loss and training-data-family mix fixed; report differences in head/input row count and whether the head is tied/dense or rank128. A byte-matched training-data claim is invalid without source order/hash receipts per arm. A small train-only sentinel must prove identical source bytes, numerical stability, EOS/Engram correctness and checkpoint/forward scorer compatibility before any expensive run. The 20/80/200M source-byte stages and 48 GPU-hour ceiling in a historical head-handoff are **proposals marked HOLD**, not automatically authorized by this task. No GPU work is queued.

**Stage 2, score fairness:** Preregister exactly one *cross-tokenizer* primary scorer on frozen source bytes. The greedy grapheme or semantic-lookback 192-byte policies tested here are draft small-context diagnostics, not yet proven useful primary language-quality scorers. Register their resets, special/normalization policy and scorer hashes before seeing model BPB. Compute sum of document NLL nats divided by ln2 × common canonical UTF-8 byte count; paired bootstrap documents (not tokens/windows), separately assess training-seed variation. The existing Q16 256-*token*-reset 1024-document pilot is a different within-16K CE/KD experiment; do not rewrite its policy or apply its 0.003 BPB screen threshold as an uncalibrated cross-vocab winner rule.

**Stage 3, teacher-fixed KD contrast:** After selecting one teacher on independent capability grounds, compare KD effects within each candidate tokenizer against that tokenizer's own CE control. Keep teacher ID and source text fixed, regenerate mapping/cache under each student tokenizer, record aligned-mask coverage, full projectable teacher mass and conditional student top-K tail without conflating their denominators. Historical frozen8K CE is teacher-independent, but is not the same CE model as a CE-trained 12K or 16K. First-piece projection fidelity remains distinct from exact decoded-string probability.

**Stage 4, N64 resource and ability decision:** Verify intact English dialogue, instruction compliance, factual multiple choice, repetition, response length and generated *decoded bytes per second* in a native token context. Separately require measured or explicitly provenance-labelled head/input/Engram memory and real N64 PI/RDRAM/RSP timing. A 16K-vs-12K token saving of ~1.4% on synthetic text is not an offsetting hardware-performance advantage by itself; 16K has additional head and embedding rows. Choose smallest Pareto-competitive deployment configuration unless the quality and resource gates explicitly justify 16K.

## 4. Further methodological guardrails and false conclusions to avoid

- The actual source SHA for Qwen16K is **known and matches the earlier review**. The absence of a **trained model checkpoint** remains unknown/blocked, and artifact admission alone is NOT a Q16 training decision.
- **Do not invent 12K/16K real BPT evidence** from this 13-doc constructed corpus; sample composition, chunk-reset boundary and tokenization path strongly affect observed BPT.
- The fresh8K control itself differs from the historical8K baseline. Comparisons of old8K-vs-Qwen-family need to be labelled full tokenizer-package comparisons, not one-variable vocabulary-size trials.
- Real Qwen-family tokenizer mergers were stored as strings, then represented as paired arrays by the installed parser. Mismatched JSON structures alone were **not evidence of altered tokenization** after verifying every merge in order and all remaining JSON structure.
- **Do not conflate** a project asset's SHA from known local storage with a trusted, independently registered experiment manifest. The latter must be immutable before heldout score visibility.
- Underlying source-data provenance, legal/eligibility constraints, all-family near-duplicate exclusions, matched optimizer exposure, model-head geometry, checkpoint integrity and physical deployment evidence are still outstanding.

## 5. Owner handoff and status

**t64-training:** take the above exact four candidate tokenizer source-file SHAs and location, validate their builder/data provenance, use fresh8K as the proper Qwen-family 8K control, freeze the matching source-byte train/heldout register and schedule a **small** 8/12/16K CE-only screen only after GPU admission and scorer correctness. Do not spend another cycle assuming the 12/16K JSONs must first be built; they already exist and passed a preliminary CPU byte-roundtrip admission on synthetic text.

**t64-codesign:** preserve Q16 prereg and its existing within-vocab scoring intact; review output-head rank/input-path/Engram resource deltas and do not promote host synthetic compression into an N64 timing claim.

**wrx-lead:** own explicit queue admission. This task did not contact a GPU host or run checkpoint forward/training.

**Research status:** The previous material artifact-availability blocker is resolved. A substantive trained-student selection, teacher-alignment validation and physical N64 cost comparison **remain**, so the correct handoff ends in CONTINUE.

STATUS: CONTINUE
