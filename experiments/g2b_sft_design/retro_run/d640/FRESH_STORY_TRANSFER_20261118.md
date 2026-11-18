# D640 TinyStories continuation: fresh-opening transfer (job 38)

**Decision:** Keep the unchanged CE parent. Do not promote or extend this TinyStories-only continuation based on this pilot.

The same D640 Q15 shared-C diagnostic and t75 policy generated each of the two checkpoint arms for twelve newly authored openings. The archived WRX80 GPU2 runner finished at 20:20:38Z with rc=0 and the exact CUDA dot canary. The verifier bound the runner, tokenizer, panel, artifacts and logged terminal; for each arm it verified all 12 output ID tapes, stop reasons and text. The sealed blind review rated each side from text before opening the answer key (one reviewer). No normalized ASCII eight-word sequence from the openings appeared in the exact 2,048-row pilot train or 96-row pilot validation files; this says nothing about overlap with original pretraining. This is not native packed-C or physical-console parity.

| Measure | Unchanged CE | TinyStories continuation |
|---|---:|---:|
| Preserved opening premise and roles | 2/12 | 0/12 |
| Used that premise to advance the story causally | 1/12 | 0/12 |
| Reached a complete ending that addressed the opening | 0/12 | 0/12 |
| Passed all three | 0/12 | 0/12 |
| Median generated tokens | 23.5 | 63 |
| EOS / cap / unexpected control | 12 / 0 / 0 | 10 / 2 / 0 |

Continuity: 0 improved pairs and 2 regressed; causal progression: 0 improved and 1 regressed. Paired descriptive bootstrap intervals for both differences include zero. The sample is small, subject to a floor effect and the judgment of one reviewer; it does not establish a general regression. It does show that longer answers did not buy coherent transfer here. The earlier Fixed95 correct-and-complete result was also unchanged (1/95 each).

Next useful experiment: from the same unchanged CE checkpoint, compare equal **non-padding token budgets** of a deduplicated, clean short-story mixture versus the current recipe with matching packing, length, learning rate, optimizer, sampler and seeds. Define held-out continuity/causality/ending and EOS metrics before training, include an untouched test panel from different story sources, audit duplicates between splits, and include a base-heldout retention check rather than promoting based on in-domain loss or length. Do not repeat this exact diagnostic or use these openings for model selection and then report them as a blind test.

Private audit pins: receipt SHA-256 `9bf63f69c8603cabd67b7d612674b15cd70f3f4d595a3bee9847dd6c2facf12e`; sealed ratings SHA-256 `84c7d483fc19f345f1d1575d28d69af71b0ef396f8beb71f9f8a2045da2b244c`.

### Preparing the next comparison (t-train.48)

`audit_story_training_budget.py` uses the pinned trainer's actual raw-text
tokenizer/loader, packer and seeded batch order on CPU. It counts labels
after masking, non-padding positions and full updates **actually
scheduled**, not documents, nominal tokens or padded positions. For a
pair, it fails unless these totals match for every seed; it reports the
within-update label count range too. Both arms must use the same
raw-text objective: comparing raw stories against chat-framed instruction
targets would change the objective as well as the data. The sizing
contract is the original D640 left history of 2, context 512 and batch 4;
do not reuse this report for a different geometry or optimizer policy.
The trainer starts a new AdamW in this mode, so both arms must apply that
same reset from the unchanged CE weights.

Historical Job31 replay, using its original hashed trainer, records and
tokenizer on WRX CPU: 2,048 records → 1,032 packed windows → 258
updates, 525,904 supervised labels and 527,952 non-padding positions.
The per-update counts and batch order hash
`9c2ae13d58de0ac49cd9fab689d8dbd22dd9af35c29b8fbddb6f238d1d7f0c99`
match the archived execution batch records, not merely the final
aggregate. This is a calibration of the counting procedure, not a
qualification of Job31 as the control. Actual current-data and clean
manifests, rights, a fresh frozen blinded panel, retention and the
independent overlap check are still required. This tool never authorizes
launch, promotion or GPU reclaim.

### Corpus custody and admissibility

The completed [corpus refresh](../../corpus_build/RESULT.md) names an
obsolete Mac working path. The manifest and summary now exist on WRX80
under `/srv/wNVM/datasets/tensor64/agentic-working-corpus-build-20261117/manifests/`.
The summary gives the existing manifest pin `ec5d08da2456…`; this check
did not rehash the 21 GiB manifest. Its associated materialized text is
under the **separate** `corpus-build-20261117/materialized_fit_refresh_v3/`
root. Do not treat materialized pre-decontamination text as admitted:
those JSONL rows carry only document ID and text.

`bind_story_corpus_rows.py` binds individually selected, hash-pinned
subsets of the two files. It checks matching IDs, corpus keep/quality/
dedup/decontamination state, recorded provenance and license, raw
UTF-8 digest, canonical normalization and digest, and duplicate content
before emitting training-loader records. It validates recorded rights
metadata, not a new license grant or story quality. One bounded real
ArcadeRTFM fixture passed across the two live roots
(doc `2fbbaffee877…`, text SHA `c78673868319…`); this is a linkage
fixture, not a story and not a qualified arm.

The refreshed, predominantly Common Corpus mix is a **prospective**
vetted control candidate, not the mixture behind the retained CE parent.
Do not use historic exposure percentages as sampler weights for v3 or
call a v3 control a replay of the original recipe. For this comparison,
freeze explicitly named general-v3 and reviewed narrative-v3 slices (or
an independently rights-cleared story source), align packing/length and
token budgets, and state which source or style factors still differ.
Add a blinded review and overlap screen against the **new** held-outs.
No dataset arm is frozen yet; no storage retirement or run was authorized.

**Feasibility screen, not a corpus estimate.** In the first 50,000 v3
manifest rows, the 42,116 kept Common Corpus rows had no useful source
family, topic or URL host in the manifest. Within the first four Common
Corpus materialization receipts, 1,581 rows met a 50–350 D640 token
window. We chose one deterministic row per shard in each of three
length bands and verified all 12 against both text digests. Manual
single-reader classification found seven legal records, three patent
extracts, one legislative extract and one site navigation extract;
**zero** were
complete short stories. See [item receipt](short_corpus_story_screen_20261118.json)
for the exact item list and classifications. This disproves “short and admitted means
story” for this slice. It does not estimate the rest of v3. Don't scale
this selection rule or treat it as a vetted coherence-control sample.
Require a separately indexed narrative source with title/work-level
provenance and complete story boundaries; for a relevant control,
review the matched prose rather than using legal extracts or site
navigation. The old local Gutenberg inventory is expressly diagnostic
and cannot substitute for source/rights review.

**Narrative inventory.** Scanned the exact publisher revisions for
[Aesop in Vernon Jones's 1912 translation](https://standardebooks.org/ebooks/aesop/fables/v-s-vernon-jones),
[Grimm in Margaret Hunt's 1884 translation](https://standardebooks.org/ebooks/jacob-grimm_wilhelm-grimm/household-tales/margaret-hunt),
and [Joseph Jacobs's Indian Fairy Tales](https://standardebooks.org/ebooks/joseph-jacobs/indian-fairy-tales).
The publisher identifies the editions as believed free of U.S. copyright
restrictions and states its own editorial work is CC0
([policy](https://standardebooks.org/about/standard-ebooks-and-the-public-domain)).
No blanket rights certification outside that scope. Preserve edition and
translator attribution, and verify permitted-use scope when freezing.

Using whole publisher-tagged paragraph-only stories, dropping headings
and footnote callouts, and the frozen D640 tokenizer, **225** distinct
stories fit 50–512 positions, for **48,126** positions (193/37,070 Aesop,
31/10,598 Grimm, 1/458 Jacobs). Only **197/36,508** fit 50–350. The
[edition receipt](story_edition_inventory_20261118.json) pins revisions and
counts; private full item receipt SHA-256 begins `e1e65410bb31e7e1`.
This sizing intentionally excludes alternate markup, doesn't cut
stories to fit, and is not proof of age/style quality, near-duplicate
removal or independence from pretraining. About 9% of the previous
pilot's non-padding token count is available before these further
filters. Do not repeat this pool eleven times to reach the old budget:
acquire more varied, bounded works or preregister a smaller effective
budget with its own control. Keep this source out of the blind held-outs.
