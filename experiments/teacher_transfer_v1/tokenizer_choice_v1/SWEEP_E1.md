# E1 tokenizer screen — CPU only

**Shortlist for a matched student pilot, not promotion:** independent **BPE 12K** and **SuperBPE 16K**, alongside the fixed p1 16K control. Compression is not quality; neither challenger has a trained-student quality result. The existing data and training gates in BAKEOFF_v2 and the experiment ladder still apply.

BPE 12K gives up one median and three p95 answer tokens versus p1, with the same number of clipped prompts and a 264,192-byte smaller estimated head. Its modeled answer-time edge is under 1%, not evidence of a physical speed win. It is a balanced head/length candidate, not a quality winner. SuperBPE 16K offers substantially fewer answer tokens at the same estimated head size as p1 and the same clipping count, but its naïve BPE pair-scan work is much higher (about 25× p1 on these prompts). Its deployment segmenter, memory behavior, pretokenizer cost and actual N64 timing are unmeasured. It is retained as the distinct high-upside algorithmic arm despite that risk, not because compression proves better student quality. At 24K it compresses further but needs a larger head; Unigram adds a distinct segmentation algorithm but no compelling length/head advantage over these alternatives on this panel.

## Results

Panel: 1,107 previously inspected examples; **tokenization metrics only, not a quality lockbox**. Inputs and answers are NFKD-normalized, decomposable accents reduced to ASCII, all remaining non-ASCII dropped. Bytes/token is total normalized answer bytes divided by answer tokens, excluding template and stop tokens. p50/p95 are nearest-rank answer-token counts. Clipping counts the rendered single user-turn prefix `[BOS, USER, text, EOT, ASSISTANT]` over 256 tokens; no optional system turn or generation reserve is included. This is the G2-B template, not a claim that every production chat has no system prompt.

Adversarial maximum is the largest token count over the fixed probes described below, not a bound over all possible ASCII strings. All models passed normalized round trips and emitted no control IDs from ordinary text on every panel prompt, answer and adversarial probe. Explicit controls are inserted separately; they are never fed into a text merge. A checked literal spelling is ordinary text, not a role marker.

| Candidate | Answer bytes/token | Answer tokens p50/p95 | Prefix clips / 1107 | Max adversarial tokens (probe) | HOST-ESTIMATED lookups/input byte mean / p95 | Head bytes estimate | Answer ms estimate |
|---|---:|---:|---:|---|---:|---:|---:|
| p1-16384 | 4.302 | 30/65 | 3 | 920 (punctuation) | 2.94 / 3.59 | 1,089,792 | 37788 |
| bpe-4096 | 3.451 | 37/83 | 4 | 1024 (repeated) | 2.89 / 3.54 | 297,216 | 41042 |
| bpe-8192 | 3.899 | 33/73 | 3 | 1024 (repeated) | 2.92 / 3.57 | 561,408 | 38112 |
| bpe-12288 | 4.142 | 31/68 | 3 | 960 (punctuation) | 2.94 / 3.58 | 825,600 | 37564 |
| bpe-16384 | 4.297 | 30/65 | 3 | 920 (punctuation) | 2.94 / 3.59 | 1,089,792 | 37831 |
| bpe-24576 | 4.492 | 29/62 | 2 | 920 (punctuation) | 2.95 / 3.61 | 1,618,176 | 39297 |
| bpe-32768 | 4.601 | 28/60 | 2 | 920 (punctuation) | 2.95 / 3.61 | 2,146,560 | 41395 |
| unigram-8192 | 3.903 | 33/73 | 3 | 1024 (repeated) | 3.64 / 3.88 | 561,408 | 38072 |
| unigram-12288 | 4.133 | 31/70 | 3 | 1024 (repeated) | 3.78 / 4.04 | 825,600 | 37648 |
| unigram-16384 | 4.284 | 30/67 | 3 | 1024 (repeated) | 3.88 / 4.16 | 1,089,792 | 37947 |
| superbpe-8192 | 4.251 | 30/68 | 3 | 1024 (repeated) | 73.23 / 118.07 | 561,408 | 34958 |
| superbpe-16384 | 4.875 | 26/59 | 3 | 960 (punctuation) | 74.45 / 119.99 | 1,089,792 | 33348 |
| superbpe-24576 | 5.239 | 24/54 | 2 | 920 (punctuation) | 74.99 / 120.87 | 1,618,176 | 33690 |

The head estimate is BAKEOFF_v2's `33,024 + 64.5 × vocabulary` bytes. Answer ms is the BAKEOFF_v2 extrapolation `mean answer tokens × (957 + 44.152 × (V/16384 − 1) + 145 × V/16384)`; it omits prompt encoding and stop costs. The sampler term is estimated, not measured full softmax; this is not physical latency or a quality comparison. No observed head placement or RDRAM-fit guarantee is implied.

### What HOST-ESTIMATED counts mean

On each normalized **prompt**, BPE and SuperBPE use their Hugging Face pretokenizer on the host, then model the exhaustive adjacent-pair scan in `visitor_cart_encode_span`: one operation is a pair-table lookup, each merge is applied in rank order, and all prompt token IDs are checked against the reference tokenizer. This includes the terminal scan, but excludes pretokenization, normalization, hash collisions, memory movement, cache and I/O. SuperBPE uses its own relaxed pretokenizer; the existing N64 pretokenizer does **not** implement that regex. Inputs beyond the existing encoder's 512-byte span limit are modeled without that limit. The ordinary-text span path is modeled; the separate special-recognizing entry point is not safe for untrusted text.

Unigram has no deployed N64 encoder here. Its separate conceptual Viterbi-lattice model counts trie edge probes from each normalized character position (space represented by SentencePiece `▁`), including a failed termination probe where applicable. All emitted SentencePiece pieces were checked to form lattice edges or ASCII byte-fallback edges. It does not count scoring, fallback overhead, normalization or memory and is **not** a port or a cycle model. Trie probes and BPE pair lookups are different operations, so their numeric values cannot be equated as instruction counts or compared as physical speed. Weighted mean divides total probes by total normalized prompt bytes; p95 is nearest-rank over per-prompt probe/byte ratios. These are host-counted work proxies, not N64 measurements, and should not be used alone to eliminate an algorithm.

Adversarial probes are eight repeats of printable ASCII (760 bytes), 1,024 repeated `a` bytes, 512 repetitions of `a ` (1,024 bytes), 40 repetitions of `!@#$%^&*()_+-=[]{};:,.?/` (960 bytes), all nine literal control spellings separated by spaces, 128 repetitions of space/newline/tab/CR (512 bytes), and eight repetitions of all 128 ASCII code points (1,024 bytes). Per-probe token counts are in `screen-final.json`. This tests fixed strings, not all worst cases. Notably, the host normalizer retains NUL, while the current visitor N64 span encoder rejects NUL and spans longer than 512 bytes; deployment needs an explicit input/chunking policy and correctness tests.

## Reproduction and limits

Inputs: Vault `tokenizer_choice_v2/fit.jsonl` SHA-256 `c002bf0f22fe715ee505040c805f04f810a24c8b32fd656c0d524bdf0f2b4a19`; inspected `lockbox.jsonl` SHA-256 `3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957`. `sweep_e1.py` checks both pins and a normalized-corpus digest before fitting or screening. Six independent BPEs and three SentencePiece Unigrams use that corpus. The three SuperBPE arms use the authors' code and tokenizers fork, 75% stage-one vocabulary and their published stage-one/stage-two regexes; source revisions and model hashes are in the Vault receipts. The author fork's logs show 3, 5 and 7 inherited merge pairs absent from the phase-two queues at 8K, 16K and 24K respectively; it skips these. Its additional colon/space and four-word merge restrictions also apply; see the retained training logs. The fork requires its isolated Python 3.12 environment; other operations use the specified tokenizer environment. BPE and SentencePiece controls retain IDs 0–8; SentencePiece unknown is ID 9.

Run the script with `--family screen --screen-output <new-name>` and `--family ops --screen-output <new-name>` in `/Volumes/NVM/AI_Agent_Runtime/venvs/t64-lightning16k-tokenizer`. It refuses to overwrite outputs. Raw per-model metrics and digests: `/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v3/screen-final.json` and `ops-e1-verified.json`; fitted models, fork logs and receipts are adjacent.

As BAKEOFF_v2 records, fit mixture and provenance are incomplete, the panel is dominated by document continuations rather than independently graded answers, and it was already inspected. There are no clean source-disjoint quality results here. The shortlist remains conditional on the independently sourced quality set, matched training and measured N64 execution; teacher alignment and student quality have not been tested.
