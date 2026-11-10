# Nemotron student tokenizer bakeoff — CPU, provisional

**Recommendation for the next controlled training comparison:** independent 12,288-ID ByteLevel BPE (`eb928ce9`); runner-up p1_v1 (`21e89114`). The 12K candidate has the lowest modeled answer latency on this panel, but its 0.40% advantage over p1 is far below the uncertainty of the timing model and the unmeasured quality difference. This is **not a tokenizer freeze**. The 8K independent candidate is another useful size control. Only the post-trained Nemotron 3.5 Lightning teacher is evaluated; thinking-off applies to the eventual teacher pass, not to this tokenizer-only measurement.

## Corpus and method

The six independent candidates were fitted **separately** using `tokenizers` 0.23.3, full byte alphabet, no normalizer and nine identical controls. Fit is 1,500 documents from the admitted TRAIN view, original text hashes checked, excluding Ultra panel source documents. View SHA-256 `d23ae76147b93e16b51d1b65b57254d3f39ff8615984957ce3eec3b4e6f87ec8`; ordered fit-document-hash digest `006965522819d65b1cae4d4fc4b59db0768462b8e3b49720acba72b6374b23b9`. The admission is **UNCLEAN**, English-filtered DCLM, not a validated balanced mixed-domain corpus. p1 was fitted to the entire view, not this 1,500-document sample.

The output panel comprises 240 accepted neutral factory answers of 24–64 p1 tokens and 27 Ultra persona answers from the qa-pilot clean provisional export/reviewed drafts, 47,571 UTF-8 bytes total. Ordered text-hash digest `22ad247bc16c00e766343770efca55fdcdc51802f6213c39dd3f32af3f8ff216`. It is disjoint from the **fit sample by answer-text and known source-document hashes**; no semantic, near-duplicate, family or contamination proof is claimed. Some Ultra source documents occur in the full TRAIN view used for p1, so p1's comparison may benefit from exposure. The panel is not a clean lockbox. **No generated short-story answers were located** in the qa-pilot reviewed candidates: the `english_short_stories` topic is mostly questions about English and literature, not story outputs. Do not treat that topic label as a story measurement. Add actual story answers before deciding production.

The 8K/16K/32K prefix candidates preserve a contiguous prefix of the source's ordered merge *list*, adding any required source operand/result vocabulary entries and filling spare rows with source pieces; control rows are remapped to the student ABI. They retain 11,890 / 25,880 / 56,765 source merges, respectively. The source contains multiple derivations and early merges with operands defined later: e.g. merge 4 refers to a later `ĠĠĠ` piece. Prefix construction includes those operands, rather than silently pretending each merge has already constructible parents. The 16K `closed` candidate uses `choice.py`'s frequency-ranked ancestor closure fitted on the first 100 fit documents; it retains eligible source merges, not a contiguous merge prefix.

The source uses `ignore_merges=true`; our restricted prefix sets it false, and controls and IDs differ. Therefore **merge-list prefix / ordinary-piece subset is not demonstrated exact teacher-to-student likelihood conversion**. No first-principles exactness or throughput gate has passed. All candidates round-tripped every panel answer as valid UTF-8, with control injection recognition disabled during ordinary text encoding; arbitrary invalid byte strings are not tested. Candidate files, per-file SHA, and the text-free panel manifest are in `/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_bakeoff_v3/`; `bakeoff.py --out /new/private/path` regenerates the measurement without overwriting a prior run.

## Results

Ranked by modeled mean milliseconds per identical decoded answer at an **assumed equal quality risk**, not measured model quality. `match` is the fraction of actual teacher token occurrences having the same byte-level token spelling **and offset span** in the student encoding, not vocabulary overlap or teacher probability mass. `T/S` is aggregate teacher tokens / student tokens over the panel, a segmentation ratio, not teacher queries or continuation cost. **Teacher next-token mass and expected continuation work: GPU pass required for every row.** Tokens exclude explicit stop/control IDs; p95 is nearest-rank answer length.

| Candidate (IDs) | tokens/answer | tokens/byte | p95 | head ms/token | T-75 ms/token | ms/answer | match % | T/S | head MiB | input MiB | SHA prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| independent 12K | 38.80 | .2178 | 51 | 33.1 | 108.8 | 43,830 | 86.55 | .908 | .787 | 3.188 | eb928ce9 |
| p1 16K | 37.39 | .2099 | 48 | 44.2 | 145.0 | 44,007 | 89.88 | .942 | 1.039 | 4.250 | 21e89114 |
| independent 16K | 37.43 | .2101 | 49 | 44.2 | 145.0 | 44,052 | 88.97 | .941 | 1.039 | 4.250 | e732640d |
| independent 8K | 41.07 | .2305 | 54 | 22.1 | 72.5 | 44,456 | 82.48 | .858 | .535 | 2.125 | 3f73e9b0 |
| independent 24K | 35.90 | .2015 | 46 | 66.2 | 217.5 | 45,643 | 90.52 | .982 | 1.543 | 6.375 | 9cf23bad |
| closed 16K | 40.16 | .2254 | 53 | 44.2 | 145.0 | 47,270 | 89.08 | .877 | 1.039 | 4.250 | 09d4772c |
| independent 32K | 35.16 | .1973 | 44 | 88.3 | 290.0 | 48,035 | 90.07 | 1.002 | 2.047 | 8.500 | ff8aaaab |
| independent 4K | 46.89 | .2632 | 61 | 11.0 | 36.2 | 48,535 | 72.37 | .751 | .283 | 1.062 | 8053f8d2 |
| prefix 16K* | 45.47 | .2552 | 59 | 44.2 | 145.0 | 53,516 | 76.61 | .775 | 1.039 | 4.250 | 2065ad8e |
| prefix 32K* | 40.38 | .2267 | 53 | 88.3 | 290.0 | 55,168 | 87.30 | .872 | 2.047 | 8.500 | a5443bcb |
| prefix 8K* | 52.17 | .2928 | 69 | 22.1 | 72.5 | 56,468 | 65.26 | .675 | .535 | 2.125 | b7d641bb |

*Prefix means contiguous merge-list prefix and ordinary source pieces, **not validated exact subset KD**. Other candidates are not strict prefixes; `closed` is source-piece subset but not a merge-order prefix. String membership alone does not establish conditional probability alignment. All rows use `GPU pass` for posterior mass and continuation cost.

## N64 cost model and gates

The reference is the specified **1,032 ms decoder base at 16K**, not a measured result for these tokenizers. The 16K physical profiler reports 44.152 ms rank-head stage, including fixed and variable work. The runtime's sampler estimate is about 145 ms **extra**, not an independently measured softmax; T-75 is repetition-penalized greedy, not a full probability softmax. We model each as linear in V and compute `ms/token = 1032 + 44.152*(V/16384 - 1) + 145*(V/16384)` and `ms/answer = mean tokens * ms/token`. This is an extrapolation; the head's fixed A factor does not scale, overlap is ignored, and the sampler's fixed work and length dependence are unknown. The cited profiler's physical baseline is instead 1,070.155 ms without sampler; a fast-PI single run was 1,025.787 ms without sampler. Thus these are comparative estimates, **not measured end-to-end latencies**. No actual T-75 softmax timing is available in this profile.

Bytes use the `EXPORT_ABI.md` untied rank-128 tiles: head `33,024 + 64.5*V` bytes and input rows `272*V` bytes; they are not tied, and exclude tokenizer tables and other model state. Input rows stream from cart, not all necessarily resident. The 16K sustained physical build already sampled 7,697,896 bytes RDRAM, 100,416 bytes above its strict limit; simply fitting a head in 8 MiB does **not** prove hot-state fit. A 32K input table alone is 8.5 MiB; both matrices consume cart capacity and compete with the other model assets. 64 MiB SC64 SDRAM and the SD bank have separate budgets. No additional vocabulary's placement or resident high-water has been physically validated.

* The 32K prefix uses **14.85% more** answer tokens than independent 32K, failing the firstprinciples 3% compression gate; its exactness/throughput gate is also unverified.
* 48K/64K were not fitted or measured: neither meets the stated 3.17%/6.15% promotion evidence requirement, nor has headroom been demonstrated. Under the *different*, more expensive linear cost model above, break-even versus 32K would require 12.16%/21.69% fewer tokens, respectively. Do not mix the review's original 827/855-ms calibration with this table.
* Latency ordering is sensitive to whether 1,032 includes sampling, as well as the linear-scaling assumption; for example, under the alternative interpretation that it includes a 145-ms 16K sampler, 12K vs p1 differs by less than 1%. Resolve using a matched physical T-75 run before deployment.

## Training controls

For independent 12K versus p1, compare freshly initialized heads/embeddings at matched architecture, source bytes, optimizer, context and compute with two paired seeds each, **CE-only versus CE plus sequence KD** from the same thinking-off Nemotron teacher. Fix a genuinely source-disjoint story/short-answer/persona panel before training, measure bytes-normalized quality, task correctness, EOS/length and answer latency, and report both seeds individually. Separately validate teacher-native controls, prefix semantics, full-head probability mass and aligned scoring throughput before any claim of exact KD. These GPU experiments are future work; no GPU or WRX was used here.
