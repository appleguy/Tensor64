# Independent tokenizer screen v2 — provisional

The CPU screen advances **refit 12K versus p1_v1 16K**, subject to the data qualifications below. At equal modeled quality, p1 is the better 16K by 0.285% modeled answer time versus the refit 16K. The refit 8K is 1.338% *slower* than refit 12K and does not pass the 2%-faster admission rule; there is no physical proof that 12K fails RDRAM while 8K fits. The 12K/p1 difference is only 0.521%, not evidence of a quality or physical-speed win. A practical *validated* tie favors 12K, saving 264,192 head bytes (258 KiB). Nemotron prefixes and closed subsets are retired from the deployable shortlist; changing teachers changes only an offline KD adapter.

## Frozen selection panel and fit

Artifacts: `/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v2/`. The panel was written and hashed before corpus construction and fitting. `lockbox.jsonl` SHA-256 **3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957**. It contains 1,107 prompt/reference pairs: 909 P1 EVAL document continuations, 95 source-grounded fact Q&A, 53 persona turns, 40 real *Alice* story continuations and two each of greetings, Unicode, Markdown, names/numbers and control cases. The 44 selected held-out factory unit IDs are in `heldout_units.txt`. Factory examples come from filter-v1; factory families that intersect P1 TRAIN are excluded. P1 TRAIN/EVAL family IDs do not intersect. A conservative shared 13-word-shingle pass quarantined candidate panel items against full P1 TRAIN; fit excludes held-out unit IDs/families and 13-word overlaps with the surviving panel. No claim is made about semantic paraphrases or short overlaps.

**This is a selection panel, not an unconsumed final-quality lockbox:** the screen has now inspected it; 909 examples are ordinary document continuations rather than question-answer correctness tasks, and the story book was already a historical diagnostic. P1 TRAIN includes a `self.gutenberg.org` family; none of the selected P1 fit documents does, but the relationship between that family and the book source requires reconciliation against *p1's full fit*. Phase manifests are pending and must be checked when available. P1 EVAL was used at the lead's express direction, so it is no longer an untouched P1 evaluation role. The source data is UNCLEAN and the factory draft fit material is **not** admitted for weight training.

Fit file SHA-256 **c002bf0f22fe715ee505040c805f04f810a24c8b32fd656c0d524bdf0f2b4a19**. It comprises 17,601 unique exact-SHA texts and 40,010,613 original UTF-8 bytes: general 26,463,124; heuristic conversation 10,753,093; heuristic visitor/Markdown 1,318,244; factory answers 1,476,152. These categories are not independently quality-certified. The desired 50/25/15/10 mix is **not met**: no real stories were fitted, and the per-teacher style cap was not implemented. This is a material limitation, not evidence that the requested output-shaped fit was achieved. The available source pins, class definitions and data caveats are in the private `NOTE.md`; the mutable individual factory draft files were not pinned before the run, so complete upstream provenance is unavailable; exact-only deduplication does not prove absence of within-fit near duplicates.

## CPU screen

All candidates use 256 byte bases, nine p1 control IDs, no normalizer, ByteLevel BPE and `tokenizers` 0.23.3. Every panel prompt and answer plus a Unicode/literal-control probe was round-tripped; ordinary text produced no control IDs. Tokens and lengths exclude template/stop IDs. `clip` counts raw prompts with more than 256 tokens; a fully rendered chat template will clip more. p95 is nearest-rank answer length.

| tokenizer | answer tokens | p95 | tokens/byte | clip % | head bytes | input bytes | modeled ms/answer | SHA prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| p1 16K | 35.18 | 69 | .2358 | .271 | 1,089,792 | 4,456,448 | 38,765 | 21e89114 |
| refit 8K | 38.79 | 76 | .2600 | .271 | 561,408 | 2,228,224 | 39,080 | 8a786316 |
| refit 12K | 36.56 | 71 | .2451 | .271 | 825,600 | 3,342,336 | 38,564 | a4c4fcb5 |
| refit 16K | 35.28 | 69 | .2365 | .271 | 1,089,792 | 4,456,448 | 38,876 | c6991e8a |

N64 cost is an **extrapolation**, not a physical run: `957 + 44.152*(V/16384-1) + 145*V/16384` ms/token, treating 957 ms as 16K decoder time excluding the roughly estimated T-75 sampler. The 44.152-ms physical head stage contains a fixed factor and cannot really scale entirely with V; sampling has fixed and length-dependent work too. The 145 ms estimate is not a measured full softmax: T-75 is repetition-penalized greedy. Head bytes = `33024 + 64.5*V`; streamed input = `272*V` under `benchmarks/n64/g3_champ16k_runtime_v1/EXPORT_ABI.md`. Actual head placement, whole-model RDRAM high-water, sampler cost and answer quality remain unmeasured. See `BAKEOFF.md` for the physical reference and earlier diagnostic.

## Next control

See `GPU_CONTROL_PLAN.md`. It is **not runnable yet**: this screen is not an adequate ≥600-item independent correctness lockbox, the requested fit mixture and style cap are unmet, training-phase source manifests are pending, and the existing trainer has no demonstrated matched-byte two-tokenizer production replay and SFT fork binding. Do not use tokenizer-fit drafts as admitted SFT examples. The measured table is useful as a CPU screen, not as permission to train or freeze a tokenizer.
