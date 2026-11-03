# English tokenizer study v2: bounded CPU evidence

Status: complete HOST tokenizer sweep; no student training or N64 measurements. Keep the provisional rank-128/16K model. No active tokenizer ABI, original evidence, lease, issue, hardware state, or existing live tokenizer file was changed. This is a source-pinned candidate investigation, not a model freeze.

## Sources and data boundary

The architecture reference is commit `40dbdaf4`, `docs/research_notes/2026-11-03_headrank_english_tokenizer_decision_space.md`, and its mission HANDOFF. Two distinct existing 16K tokenizers are retained: the historical Lightning/Nemotron subset pinned by the architecture work, and the current SCO-396 Mellum-selected candidate. Confusing their identities changes the apparent compression gain. Full source paths and hashes are in `aggregate_results.json`.

The private input is `plain_ascii_core_CANDIDATE_ONLY.jsonl`, 14,808,685 bytes, SHA-256 `33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94`, copied read-only from the existing WRX80 candidate area. It contains 3,370 dialogues derived from the declared TRAIN-only smol-smoltalk material. Upstream revision is `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`; declared parent TRAIN hash is `af326a261a35135b5125c453abdc9ecef95481c4e72c4757f356c3ea32adfb2e`. This run verified the candidate file hash, not the entire upstream parent file. The prior strata sample came from 12 spaced byte windows with 800 complete records per window; filtering then selected this ordinary-ASCII subset. This is a convenience sample, not a random or representative English corpus.

Fit uses only 8,426 assistant messages / 11,798,376 original bytes from smol-magpie-ultra-short and smol-contraints (the stored label's spelling). Development uses separate source families: openhermes-50k, everyday-conversations, explore-instruct-rewrite. The identical assistant development set has 444 messages / 153,850 bytes; user development has 439 messages / 101,662 bytes. All candidates receive the same exact original byte strings in the same order. Forty-seven unsupported or reserved user messages were excluded from every candidate's common comparison domain; this does not establish arbitrary-Unicode input coverage. No normalization changes the shared bytes.

Length-prefixed manifests pin TRAIN `537865bfcf067f72c5db3d5ef55a26dceb9af5ccbb46cecdeeb6eaa87ea24fc6`, assistant DEV `b7ebd42010d2b7ba9b3184e1dd9e95151ab500a102ea0451a8e28ef9550e68c1`, user DEV `cab161ef0b601a94b140feb2d8af36d5976912e25ba8e4de80fe11af4a1e1e16`. Zero exact training messages matched the development text removal guard. Semantic near-duplicate auditing was not performed. The existing baselines' original training exposure to these development strings is not certified. Candidate provenance does not substitute for rights, leakage or model-training admission. These results are development measurements, not a held-out model-quality claim.

## HOST compression and sequence lengths

| Candidate | Assistant tokens | Assistant bytes/token | User bytes/token | Assistant p95 length | Max length | Single-byte tokens | Unseen word fertility |
|---|---|---|---|---|---|---|---|
| Lightning subset 16K | 36,779 | 4.183094 | 4.268464 | 347.90 | 861 | 19.476% | 3.319 |
| Mellum selected 16K | 37,447 | 4.108473 | 4.228165 | 353.40 | 952 | 21.972% | 3.243 |
| Native 8K | 37,534 | 4.098950 | 3.896141 | 334.90 | 986 | 15.335% | 3.692 |
| Native 12K | 34,634 | 4.442167 | 4.246710 | 302.40 | 916 | 14.027% | 3.545 |
| Native 16K | 32,915 | 4.674161 | 4.448713 | 296.05 | 871 | 13.264% | 3.464 |
| Native 24K | 30,644 | 5.020559 | 4.755894 | 270.40 | 827 | 11.960% | 3.330 |
| Native 32K | 29,246 | 5.260548 | 4.965420 | 256.85 | 782 | 11.123% | 3.192 |
| Native 16K cap48 | 32,913 | 4.674445 | 4.448713 | 296.05 | 871 | 13.265% | 3.464 |

Bytes/token divides pooled original bytes by pooled ordinary-text tokens. Quantiles use linear interpolation across complete messages. Single-byte fraction counts emitted tokens whose decoded piece is one byte. Unseen word fertility is isolated encoding of the 699 case-folded ASCII word occurrences absent from the fit set; it is a diagnostic, not contextual span alignment. The full aggregates include source breakdowns, p50/p90/p95/p99/max, rare-token frequency, and unused IDs.

The new 16K uncapped tokenizer improves assistant bytes/token by 11.74% against Lightning and 13.77% against Mellum on this sample. Native12K also improves pooled compression. However, new16K unseen-word decomposition is worse than both baselines. Vocabulary growth improves mean compression while allocating more low-frequency tokens; none of this measures learned answer quality or bits per byte.

## HOST cost and concrete binary assets

| Candidate | HOST JSON bytes | Decoder bytes | All binary assets | Max piece bytes | HOST encode MB/s | HOST decode MB/s | Encode + guard MB/s |
|---|---|---|---|---|---|---|---|
| Lightning subset 16K | 603,071 | 172,399 | not exported | 32 | 4.557 | 35.633 | n/a |
| Mellum selected 16K | 557,001 | 167,429 | not exported | 48 | 5.442 | 38.895 | n/a |
| Native 8K | 575,440 | 85,300 | 199,602 | 34 | 5.362 | 37.206 | 4.516 |
| Native 12K | 886,082 | 135,978 | 340,392 | 60 | 4.847 | 37.853 | 4.144 |
| Native 16K | 1,205,674 | 189,701 | 418,691 | 68 | 5.003 | 37.707 | 4.255 |
| Native 24K | 1,860,270 | 303,651 | 712,865 | 73 | 4.841 | 35.750 | 4.150 |
| Native 32K | 2,529,882 | 424,058 | 882,424 | 82 | 5.093 | 38.515 | 4.343 |
| Native 16K cap48 | 1,205,394 | 189,583 | 418,573 | 47 | 5.368 | 38.501 | 4.539 |

MB means 1,000,000 original bytes. Rust-tokenizers timings used the same 356 complete development-prefix messages / 131,388 bytes, one warm-up and median of five repetitions. The native Python input guard is separately charged in the last column. Runs used CPU only on Scotts-Mac-Pro.local, Python 3.12.16 and tokenizers 0.22.1, with `TOKENIZERS_PARALLELISM=false`, `RAYON_NUM_THREADS=2`, and `nice -n 10`. Shared-host noise makes small timing differences unqualified. Native fitting took approximately 16–29 seconds per candidate. The full fit, evaluation, frequency analysis and deterministic replay took 472.78 seconds. These rates are not N64 or cartridge performance.

Baseline decoder sizes are derived offset-table-plus-byte-pool sizes, not their complete production ROM layouts. Native assets were actually written and hashed: `decoder_offsets.u32be` = 4(V+1) bytes; `decoder_pool.bin` = observed byte pool; `merge_order.u16be` = 6(V-107); `ascii_base_ids.u16be` = 256; optional `merge_lookup.u32be` = 4 times the next power of two at least 2(V-107). Total native binary asset bytes include all five, with no translation weights. HOST JSON is not the console payload.

The 16K optional cap48 sensitivity yields an actual maximum piece of 47 bytes, saves 118 binary bytes, and changes assistant DEV by only two tokens. Its synthetic results match uncapped16K. This is a useful bounded-decoder candidate, not evidence that a 48-byte cap optimizes quality. The uncapped candidates require maximum pieces of 34/60/68/73/82 bytes across 8/12/16/24/32K.

## Correctness validation and unresolved runtime cost

All six new candidates passed 53 native boundary cases, all common assistant/user/synthetic round trips, and independent reconstruction from the binary assets on 158 fixtures / 35,904 bytes. The independent heap BPE encoder matched every Rust token ID; all 14 unsupported or reserved-input cases were rejected. Fixtures include all 98 allowed bytes, empty input, repeated text, whitespace, the synthetic probes, and bounded prefixes of real development messages. A second independent 16K fit produced a byte-identical tokenizer JSON. This is finite HOST evidence; firmware correctness and all-input equivalence remain gates.

The optional pair hash index is deliberately provisional and performs poorly: successful lookup averages range from 19.3 to 34.4 probes, maxima 278–620. Its low-bit multiplicative hash poorly mixes the packed left/right IDs. The Python reference encoder uses a dictionary and therefore does not benchmark the exported index's access cost. Correct lookup and compact size do not establish acceptable R4300 or cartridge latency. Replace/qualify the lookup design in a new version before deployment; preserve these original artifact hashes.

The observed lazy heap peaked at 2,047 entries for 2,048 input bytes and 3,070 total pushes. Do not use this observation as a universal bound. With B initial bytes, at most B-1 successful merges and at most 3(B-1) total candidate pushes bound a straightforward lazy-heap implementation. A proposed unoptimized C layout with byte input B, uint16 IDs 2B, two int32 links 8B, live flags B, and 24-byte heap records has a conservative workspace ceiling 84B-72 bytes, before allocator alignment, output arrays, control framing and table caches. At B=2,048 that is 171,960 bytes. An optimized compact layout could reduce it; only implemented allocation/lifetime measurements may reclaim that budget.

Cartridge placement keeps static tables out of resident model memory, but PI fetch/cache buffers, binary-search or hash probes, prompt scratch, output piece buffers and screen/serial output still consume resources. Pre-tokenization can release workspace before decode only if the real control flow and allocator prove non-overlap. Decoder offsets and byte-pool access remain live during generation. Charge maximum piece length, DMA alignment and staging, text formatting and native-control state. SC64 capacity alone does not make tokenizer residency free.

## Synthetic category diagnostics

These 26 authored cases / 2,197 bytes were not used for fit. They are deterministic smoke probes, not representative corpus estimates or factual-answer tests. Higher numbers mean fewer tokens for identical bytes.

| Candidate | prose | dialogue | factual_prompts | names | numbers | punctuation | markdown | long_tail | literal_teacher_markers |
|---|---|---|---|---|---|---|---|---|---|
| Lightning subset 16K | 5.263 | 4.294 | 4.000 | 2.242 | 1.298 | 2.333 | 2.252 | 2.395 | 2.750 |
| Mellum selected 16K | 5.263 | 4.056 | 4.063 | 2.187 | 1.305 | 2.476 | 2.148 | 2.416 | 2.655 |
| Native 8K | 4.348 | 3.476 | 3.012 | 1.830 | 1.744 | 2.071 | 1.902 | 2.575 | 2.232 |
| Native 12K | 4.688 | 3.696 | 3.282 | 1.868 | 1.879 | 2.115 | 2.017 | 2.575 | 2.484 |
| Native 16K | 4.839 | 3.893 | 3.325 | 1.921 | 1.964 | 2.183 | 2.017 | 2.625 | 2.525 |
| Native 24K | 5.357 | 4.294 | 3.657 | 2.069 | 2.037 | 2.281 | 2.035 | 2.730 | 2.610 |
| Native 32K | 5.660 | 4.424 | 3.821 | 2.118 | 2.137 | 2.388 | 2.090 | 2.786 | 2.702 |
| Native 16K cap48 | 4.839 | 3.893 | 3.325 | 1.921 | 1.964 | 2.183 | 2.017 | 2.625 | 2.525 |

Native16K improves numbers and the long-tail strings, while losing compression on these names, prose, dialogue, factual prompts and Markdown versus the baselines. A combined overall average hides these differences. Literal teacher markers remain ordinary ASCII strings; they must not silently become native role or think controls. Native control tokens are tested through framing/boundary rules rather than counted as visible output bytes.

## SIM-only final-text throughput sensitivity

Let BPT be bytes per ordinary generated token. For a fixed generated byte workload, final-text throughput is B / (prompt tokenization + model generation + decoder/PI + output handling + synchronization), with hidden reasoning and control-token generation included in elapsed time but excluded from visible B. Only when non-model costs and output distribution are held constant does the simplified proxy become BPT times model tokens/second. Our development BPT is only a proxy for that future generated distribution.

Parent Tick same-body resident rank128 scenarios give break-even BPT changes relative to16K/r128: 12K -0.8449%, 24K +1.69489%, 32K +3.38473%. The table applies `candidate_BPT / baseline_BPT / (1 + threshold/100)` to the HOST assistant compression. It is a combination of HOST and SIM, not measured generated English bytes/second.

| Candidate | Versus Lightning16K | Versus Mellum16K |
|---|---|---|
| Native 12K | 1.0710x | 1.0904x |
| Native 16K | 1.1174x | 1.1377x |
| Native 24K | 1.1802x | 1.2016x |
| Native 32K | 1.2164x | 1.2385x |
| Native 16K cap48 | 1.1175x | 1.1378x |

The32K scenario is a mathematical sensitivity only: the parent's historical same-body accounting reaches 8,421,872 bytes, exceeding both physical8MiB (8,388,608) and the owner stretch budget8,357,228. Do not promote it as a champion-fit configuration. The different tokenizer binary sizes and actual cache/workspace overlap must also be integrated into every feasible case. Rank192 versus128 must first be qualified with the same tokenizer so model-head quality changes are separable from vocabulary changes.

## ABI and qualification decision

`candidate_abi_v1.json` is a proposed research ABI honoring `OWNER_ASCII_ONLY_STUDENT_POLICY_20261103.md`. It allows98 ordinary bytes (printableASCII,HT,LF,CR), reserves nine native IDs, rejects unsupported input and native control spellings, and emits no arbitraryUnicode. There is no normalization or host tokenizer-translation model. Existing tokenizer ABIs and teacher artifacts remain immutable. The policy's eight-control example is illustrative: this candidate explicitly uses nine, so learned merges are V-107, including16,277 at16K. Any change to coverage, normalization, IDs, merge order, pieces or the eventual input bound requires a new candidate ABI version and new dataset/weight/export pins.

Recommendation: retain rank128/16K. Qualify128vs192 first at the exact current tokenizer/model/data identity. Native12K and16K are promising compression candidates for a subsequently admitted balanced corpus and matched training comparison; current synthetic regressions prevent an English-quality claim.24K deserves a memory-qualified sensitivity after those results.32K requires a different genuinely feasible architecture. Rank96/256 admission depends on the integrated memory/quality frontier. No trained-quality or physical-throughput winner exists in this experiment.

See `QUALITY_PLAN.md` for the admission, matched-budget BPB/answer, physical runtime, and promotion gates. `aggregate_results.json` contains complete measurements, source paths, source manifests, deterministic replay and binary-validation references. Raw corpus, fitted vocabulary, merges and per-candidate artifacts remain in the private asset area.

## Tokenizer artifact identities

| Candidate | Tokenizer SHA-256 |
|---|---|
| Lightning subset 16K | b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98 |
| Mellum selected 16K | cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582 |
| Native 8K | 60745bf5d47253f3e977f7cff69ab96e4e21967f049dd1d2e904f76f9820e013 |
| Native 12K | 76b5734f70f971e3cca847578f7c6850942bdca7b630bb30bc20633e15a889aa |
| Native 16K | dd5f27c2d4c0cc8bd44082f29f1658b554c0e505a8e32c444cfb5aef52ed0552 |
| Native 24K | 3cbb782985d2f6e7401c5daebc57f12aa0bd2c9ecdbb8a2d28f89b5d4aa4fc5e |
| Native 32K | 935c488bb214891fd201adcfadc41391bd7aee55e56f78764b29c1155e364057 |
| Native 16K cap48 | b0f043b77618893a7e6975416a5ba00ea8f07aeffd9c164cbb97e506aa461a07 |
