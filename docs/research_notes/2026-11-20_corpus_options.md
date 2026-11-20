# Training-corpus options for the console model (for owner discussion, 2026-11-19)

Lead's note. I spot-checked three key numbers from the draft below and all three held:
- 556 human stories.
- P2 = DCLM-Edu: ADMISSION.md says "dclm_edu0 100.000%".
- Fit at 128 / 512 / 2,048 re-measured from the token files: stories 1.8 / 84.1 / 100%, P2 1.4 / 29.6 / 89.4%.

My document counts differ from the draft's by about 0.1%, because of how BOS is counted. Estimates for sources not yet downloaded are still unmeasured. The companion training-recipes note is `2026-11-20_convergence_recipes.md`.

## Lead's recommendation
1. **The run now on the flux 3090 is close to Option C.** Its weights are not the C weights: stories 30%, edu web plus Cosmopedia 45%, P2 25% (live argv `--mix fineweb=0.45,tinystories=0.30,instruct=0.25`, checked 2026-11-19). Let it finish; it is the control arm.
2. **Next run: Option B**, a story and dialogue core plus short facts and short explanatory pages. Add a short final stage on units that fit whole in 128 tokens (the console window). Before training, measure each new source on a 10k-row sample with the frozen tokenizer.
3. **What the owner should know:**
   - **P2 is DCLM-Edu.** The "dirtiest source" we dropped is still in the run through the P2 slot, though it now passes the same no-code/no-math/English filter.
   - **Human stories are only 0.017% of the story slot.** Option B or D would fix that.
4. **Decisions for the owner:**
   - Keep P2 at 25%, cut it to 5–10% or drop it?
   - Accept share-alike licences (Simple English Wikipedia, TinyStories, Dolly)?
   - Option B (mostly synthetic stories) or Option D (about 75% human, pre-1919 language)? Or run both as equal-token comparisons?

---


## Summary (5 lines)
1. In today's fresh-run corpus (6.67B tokens) the "story" slot is 99.98% synthetic SimpleStories. Only 556 human public-domain stories (120,336 tokens) are in it, and the "P2 web articles" slot is DCLM-Edu text under another name.
2. Measured from the shipped token files: 1.1% of documents fit whole in 128 tokens, 41% in 512 and 95% in 2,048. By tokens, only 15% of training tokens come from documents that end inside a 512-token window, so the model rarely trains on an ending.
3. Option A (stories + dialogue, about 2.5B tokens, mostly synthetic) gives the most whole short units. Option B (A + short facts) adds Simple English Wikipedia and short FineWeb-Edu pages. Option C (today's files re-weighted, no download) is the cheapest. Option D (human-heavy: PG-19 / Standard Ebooks / Simple Wikipedia) pushes the human share to about 75% but needs chunking.
4. Recommended discussion order: C first (ready now), then B as the main candidate. A and D are the two extremes for testing synthetic monotony against human variety. All new downloads total under 30 GB and take minutes, not hours (estimate).
5. Open risks: share-alike licences (Simple Wikipedia, TinyStories, Dolly), only 100 records of human ARL stories (60 are a sealed eval panel, so ARL cannot be training data), and the regex code/math filter's false rejects on science prose (not measured).

Notation: "fit at N" means the whole document, including BOS and EOS, is at most N tokens of the frozen 8K tokenizer. "Measured" means I computed it today by scanning EOS (id 1) positions in the shipped uint16 token files listed in the table below. I did not save a script; the method is the per-document gap between EOS tokens. "Estimate" means a derived number, and "not verified" means I found no source for it.

---

## 1. Current fresh-run corpus (already built today; not a new proposal)

Source: `/Volumes/NVM/Tensor64-Private/working/fresh-run-20261119/MANIFEST.md`. The filter is `.../fresh-run-20261119/filter/main.go`, a document-level regex rejector: strong-code patterns, 2 or more code-shaped lines, strong-math patterns, 3 or more distinct math words (2 or more if the document is under 400 words), and the same rule for programming words.

| Slot (trainer name) | Real contents | Train tokens | Docs | Median / mean / p90 tokens per doc (measured) | Fit 128 / 512 / 2,048, docs (measured) | Tokens from docs fitting 512 (measured) | Human? |
|---|---|---:|---:|---|---|---|---|
| tinystories | SimpleStories 2.11M + 556 human PD stories | 697,751,475 | 2,112,914 | 305 / 330 / 558 | 1.8% / 84.1% / 100% | 71.5% | 99.98% synthetic |
| fineweb (Cosmopedia v2 part) | Cosmopedia v2, filtered | 1,477,137,229 | 1,686,613 | 809 / 876 / 1,309 | 0.0% / 6.8% / 99.6% | 3.2% | synthetic (Mixtral) |
| fineweb (FineWeb-Edu part) | FineWeb-Edu dedup, filtered | 3,729,970,791 | 3,584,737 | 723 / 1,041 / 2,021 | 1.1% / 34.3% / 90.3% | 10.6% | human web |
| instruct | "P2 web articles", filtered | 761,302,102 | 704,668 | 787 / 1,081 / 2,104 | 1.4% / 29.6% / 89.4% | 8.9% | human web |
| **All** | | **6,666,161,597** | **8.09M** | | **1.1% / 41.2% / 94.7%** (doc-weighted, estimate from the rows above) | **15.1%** (estimate from the rows above) | **~67% human by tokens** (FineWeb-Edu + P2) |

Token files scanned: `bins/train_tinystories.bin`, `bins/train_instruct.bin`, `bins_cosmo/train_fineweb.bin` (Cosmopedia only) and `bins_fwe/train_fineweb.bin` (FineWeb-Edu only; 7,459,941,582 bytes = 2 × 3,729,970,791). All are under `/Volumes/NVM/Tensor64-Private/working/fresh-run-20261119/`. Measured document counts are train-only, slightly below the manifest because every 1,000th document goes to val.

Findings the owner should know:
- **The human story share is tiny.** `/Volumes/Vault/Tensor64/d640-story-supply/frozen-v2/human-pd-clean.jsonl` has 556 rows and 120,336 body tokens (I summed `body_tokens`). That is 0.017% of the story slot.
- **The "P2 web articles" slot is DCLM-Edu.** `/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1/ADMISSION.md` says "Source mix: dclm_edu0 100.000% documents", 789,952 documents. The P2 filter input count is exactly 789,952 (keep + all reject classes in `filtered/p2.stats.json`), and `/Volumes/Vault/Tensor64/b-913l8-refresh/p2.jsonl` (3.72 GB) was built with the same source tokenizer id `21e89114` (`b-913l8-refresh/build_mix_8k_v2.log`). So "DCLM-Edu dropped" holds only for the raw DCLM-Edu slot; an earlier admission of DCLM-Edu is still in. The match is by count and tokenizer id; I did not compare rows.
- **Filter rejection rates** (computed from `filtered/*.stats.json`; rejected = all non-keep classes):

| Source | Input docs | Rejected | Code | Math | Math words | Programming words | Non-English |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cosmopedia v2 | 1,842,253 | 8.4% | 79,768 | 18,441 | 35,648 | 18,931 | 2,852 |
| FineWeb-Edu | 4,007,337 | 10.5% | 53,170 | 141,000 | 155,635 | 48,869 | 23,926 |
| P2 (DCLM-Edu) | 789,952 | 10.8% | 10,630 | 28,585 | 26,522 | 10,828 | 8,719 |
| Stories | 2,116,252 | 0.16% | – | 3 | 3,297 | 38 | – |

  Before filtering, the old parent mix had 2–4% code characters and 2–8% math characters (`/Volumes/NVM/AI_Agent_Runtime/workspaces/lead/lanes/t64-fresh-recipe/CODE_MATH_AUDIT.md`). The false-reject rate of the new filter (science or history prose that mentions "formula", "percent" or "graph of") has **not been measured**. A 200-document hand read of the rejected `mathvocab` class would settle it; reject samples are in `filtered/*.samples.jsonl`.
- Chars per token, used below to estimate new sources (from the stats files ÷ train tokens): stories 3.74, Cosmopedia 4.21, FineWeb-Edu 3.84, P2 3.79. I use **3.8 chars/token** for human English prose.

## 2. Inventory: English text on disk from the last ~5 weeks (read-only walk)

Model weights, KD caches and probe outputs were skipped. Sizes come from `ls`/`du`.

| Dataset | Path | Size | Docs / tokens (from) | Human / synthetic | Licence note | Shape | Code/math? |
|---|---|---|---|---|---|---|---|
| SimpleStories (parquet, 7 train shards + test) | `/Volumes/NVM/Tensor64-Private/working/fresh-run-20261119/raw/simplestories/` | ~1.68 GB parquet; `raw/simplestories.jsonl` 2.67 GB | ~2.11M stories (MANIFEST) | synthetic | MIT (HF card, recorded in `lanes/t64-d640-story-supply/SOURCES.tsv` S05/S17) | short stories | negligible (3 math rejects) |
| Human PD stories, frozen v2 | `/Volumes/Vault/Tensor64/d640-story-supply/frozen-v2/human-pd-clean.jsonl` | 274 KB | 556 rows / 120,336 tokens (summed) | human | US public domain per row (`license` field) | short stories / fables | no |
| PD source books (Baldwin, Aesop, Grimm, Potter, Bierce's Fantastic Fables, Ade's Fables in Slang, Sandman's Goodnight, Very Short Stories…) | `/Volumes/Vault/Tensor64/d640-story-supply/pd-sources/` | 1.0 MB | 10 works | human | PD; `metadata.yaml` / `LICENSE.md` per work | stories and fables | no |
| ARL Creative Visual Storytelling | `/Volumes/Vault/Tensor64/d640-story-supply/source-samples/arl-narratives.jsonl`; sealed panel `.../sealed-panel/arl-panel-v1.jsonl` | small | 100 records, **60 of them the sealed eval panel** | human | CC0 | short narratives | no |
| TinyStories pilot (1 of 4 train shards + val) | `/Volumes/NVM/Tensor64-Private/working/d640-tinystories-pilot-20261118/` | 249 MB + 10 MB parquet | pilot records 2,048 train / 96 val (`records/manifest.json`) | synthetic (GPT-3.5/4) | CDLA-Sharing-1.0 (manifest) | short stories | not measured; expected near zero |
| Cosmopedia v2 raw / admitted | `/Volumes/Vault/Tensor64/b-913l8-refresh/raw_all/cosmopedia_v2.jsonl` (7.2 GB), `admitted/` | see §1 | 1.84M admitted | synthetic | ODC-BY / Apache (open data map) | textbook-style essays, ~880 tokens | yes before filter |
| FineWeb-Edu dedup raw / admitted | `.../b-913l8-refresh/raw_all/fineweb_edu_dedup.jsonl` (19.8 GB) | see §1 | 4.0M admitted | human web | ODC-BY | educational web pages | yes before filter (3.5% math docs) |
| DCLM-Edu raw (dropped) | `.../b-913l8-refresh/raw_all/dclm_edu.jsonl` (24.3 GB) | 24.3 GB | 3.11M rows in 4 shards (`experiments/g2b_sft_design/corpus_build/source_inventory.json`) | human web | CC-BY-4.0 (map) | web pages | dirtiest per audit (7.9% math chars) |
| P2 (DCLM-Edu-derived admission) | `.../b-913l8-refresh/p2.jsonl`; `/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1/` (1.3 GB) | 3.7 GB | 789,952 docs / 851.8M tokens on the old tokenizer (ADMISSION.md) | human web | private research only; no release clearance claimed (ADMISSION.md) | web articles | yes before filter |
| Retro / GameFAQs | `/Volumes/Vault/Tensor64/b-913l8-refresh/retro_admitted.jsonl` | 237 MB | 34,947 docs / 139.2M tokens (`build_mix_8k_v2.log`) | human | **user-written game FAQs; licence not recorded** | walkthrough prose, button sequences | low code; many control strings |
| Common Corpus subset (materialized) | `/Volumes/Vault/Tensor64/corpus-build-20261117/materialized_fit_refresh_v3/` (301 files) | 45 GB | 3.22M docs / 27.2B tokens (`/Volumes/Vault/Tensor64/agentic-working-corpus-build-20261117/manifests/d640_standard_refresh_v3.summary.json`) | human | per-row open licences (fetch list `.../sco292_demo_dryrun_v1/clean-source-v1/experiments/t64_quality/g4a_fetch_list_cc_v1.json`) | **patents, court opinions, OCR'd old newspapers, government reports, some old books**; mean ~8,450 tokens/doc (estimate from the summary) | patents and science contain formulas; OCR noise is heavy (my 100-doc head sample) |
| Pan Docs + ArcadeRTFM | in the same materialized dir; `/Volumes/Vault/Tensor64/corpus-build-20261117/retro/` | ~11 MB | 5.58M unique tokens (summary json `retro_tier`) | human | CC0 | hardware reference, register tables | **yes, technical/hex: excluded under the owner rule** |
| P1 admission (subset of P2) | `/Volumes/NVM/Tensor64-Private/working/corpus_admission_p1_v1/` | 1.1 GB | 43,778 train docs (ADMISSION.md) | human web | as P2 | web | as P2 |
| Chat supply (SFT) | `/Volumes/NVM/Tensor64-Private/working/chat-supply-20261114/records_fit8k16k.jsonl`, `store-v1/` | 20 MB | 22,861 records; mostly an instruction-following set (12k) and SmolTalk rows (5.9k), plus Dolly, Tulu, OASST, No Robots | mixed | per source; No Robots is CC-BY-NC | short Q&A chats | some; persona/refusal not screened by the new rule |
| Teacher answers (LFM3) | `/Volumes/NVM/Tensor64-Private/working/nemo-teacher-gen/` | 951 MB (mostly logits) | 23,072 items | synthetic | teacher output | short answers with markdown | low |

Not counted as corpora: `/Volumes/Vault/Tensor64/kd_lfm3_d1`, `teacher_cache_*`, `think_gen_20261116`, `t-train33/mix*` (re-tokenized copies of the above), `d640-synth` (11 GB of build outputs), `training_panel`, model checkpoints.

Takeaway: the only on-disk sources that are both whole-document short and non-code/math are SimpleStories, the 556 PD stories, the TinyStories pilot shard and the chat-supply rows. Everything else is long web or OCR.

## 3. Not yet downloaded: candidates (English, non-code, non-math)

Starting point: `/Volumes/NVM/AI_Coding_Projects/Tensor64/docs/research_notes/2026-11-19_open_training_data_map.md`. Dropped under the owner rule: GSM8K, every math/proof/PrismMath set, libdragon and N64 headers, Terminal and code sets, OpenMath*, FineMath, OpenWebMath. Rows, licences and parquet sizes below come from the HF API (`/api/datasets/<id>` cardData; `datasets-server/size`), fetched 2026-11-19. Token counts are **estimates** at 3.8 chars/token unless marked.

| Source | Licence (card) | Size | Est. tokens | Human/synth | Shape | Why it may help coherence | Notes |
|---|---|---|---|---|---|---|---|
| TinyStories (roneneldan) | CDLA-Sharing-1.0 | 2,141,709 rows, 1.0 GB parquet | ~0.45B (estimate) | synthetic GPT-3.5/4 | very short stories | whole stories with endings; fit 512 is likely near 100% (estimate, not measured) | one shard on disk already; template monotony; share-alike on the data |
| TinyStoriesV2_cleaned (fhswf) | API says "other"; the map says CDLA-Sharing-1.0 | 2,714,781 rows, 1.14 GB parquet | ~0.55B (estimate) | synthetic GPT-4 | very short stories | cleaner spelling, explicit EOS | licence field conflict: **not verified** |
| Cosmopedia v1 "stories" config | Apache-2.0 | 4,992,964 rows, 11.9 GB parquet | ~2–2.5B (estimate; memory size 21.4 GB includes prompts) | synthetic Mixtral | stories for several audiences | far more topic variety than SimpleStories; upstream `audience`/`format` fields allow a young-children or short-story cut | local Cosmopedia v2 copies dropped those fields (checked `raw_all` and `raw_old` heads: only `id`, `text`) |
| SODA (allenai) | CC-BY-4.0 | 1,486,896 dialogues, 884 MB parquet | ~0.3B (estimate) | synthetic GPT-3.5, grounded in commonsense | short narrative + multi-turn dialogue | everyday two-person conversation with a scene line; whole units | GPT-3.5 output terms; check for assistant phrasing |
| Simple English Wikipedia (wikimedia/wikipedia `20231101.simple`) | CC-BY-SA-3.0 / GFDL | 241,787 articles, 157 MB parquet (963 MB in memory) | ~0.2B (estimate) | human | short encyclopedic | plain-word facts; many stubs fit 128 (estimate, not measured) | share-alike; screen math/chem articles and lists |
| PG-19 (deepmind) | Apache-2.0 wrapper; texts are PD (pre-1919) | 28,752 books, 11.74 GB download | ~3B (estimate) | human | whole books | high narrative variety, real endings at chapter level | whole books never fit; must be cut at chapter/paragraph boundaries; archaic style; some math/science books need the document filter |
| Standard Ebooks | CC0 for their markup/edits; texts PD (site footer) | catalogue size not verified | not verified | human | proofread PD books, incl. short-story collections | cleanest PD prose; easy to split into stories | a bulk-download page exists; terms not read (not verified) |
| Project Gutenberg children's and short-story bookshelves | PD per edition | per work | ~0.05–0.3B for a curated set (estimate) | human | fables, fairy tales, readers | matches the existing PD story pipeline (`training_material/clean_pd_books.py`) | PG trademark header must be stripped; edition-level PD record |
| English Wikinews | CC BY 2.5 (historical); en switched to CC-BY-4.0 Dec 2024 (Meta RFC) | ~21,000 articles (2016 figure) | ~10M (estimate) | human | short news reports | short, complete, factual, with real endings | project read-only since May 2026 (web search); small |
| OpenAssistant oasst2 (English subset) | Apache-2.0 | 135,174 messages, all languages, 67 MB | <20M (estimate) | human | dialogue trees | real human question/answer turns | many coding/math threads: strict filter; persona/refusal turns to strip |
| Dolly 15k | CC-BY-SA-3.0 | 15,011 rows | ~3M (estimate) | human | short Q&A | short human answers | some already in chat supply; share-alike |
| Nemotron Pretraining Specialized v1.2, Fact-Seeking | CC-BY-4.0 (map) | 35.03B tokens; 21.8% of sampled rows ≤64 tokens, 85% ≤128 (map, measured there with the frozen tokenizer) | cap at 0.3–0.5B | synthetic Qwen3 from Finewiki | short factual Q&A | the only large source already shaped like 128-token whole units | STEM rows carry math; Q&A template monotony; per-row licence field |
| SmolTalk "everyday-conversations" | Apache-2.0 (new subset) | 2,379 rows, 1 MB | <2M | synthetic | short small-talk chats | short whole dialogues | tiny; assistant persona phrasing |

Looked at and **not recommended**: DailyDialog (CC-BY-NC-SA), No Robots (CC-BY-NC), ROCStories (no licence from the primary source), ProsocialDialog (CC-BY-4.0, but the content is safety/refusal-style replies, which breaks the persona/refusal rule), WritingPrompts / Reddit / BookCorpus / OpenSubtitles (rights), BabyLM (a mix including CHILDES, which is CC-BY-NC-SA, and Switchboard; licences per component not verified), Wikipedia full English (long; Simple English covers the need), Nemotron-CC (click-through gate).

## 4. Corpus options

Shared filters for every option:
1. The existing document filter (`filter/main.go`), run on every new source.
2. English check.
3. Exact + MinHash dedup across sources.
4. Decontamination against `/Volumes/Vault/Tensor64/d640-story-supply/sealed-panel/arl-panel-v1.jsonl`, `.../source-samples/eval-panels.jsonl` (480 P2 dev/eval docs + 12 openings) and the opening lines in `experiments/t64_quality/sample_checkpoint_panel.py`.
5. A persona/refusal phrase screen ("As an AI", "I can't help with").
6. Boilerplate strip (Gutenberg headers, wiki footers).

"Fit" below is the share of **documents** that fit whole. For new sources it is an **estimate** unless marked.

### Option A: Story-and-dialogue core (~2.5B unique tokens)
- **Sources:**
  - SimpleStories 0.70B (on disk)
  - TinyStoriesV2_cleaned ~0.5B
  - Cosmopedia v1 stories, filtered to the shorter or young-audience part, capped at 0.8B
  - SODA ~0.3B
  - Gutenberg/Standard Ebooks fables, fairy tales and short stories, split into single stories, ~0.1–0.2B
  - existing 556 PD stories
- **Human share:** ~5–8% (estimate).
- **Fit:** 128 ≈ 5–15%; 512 ≈ 85–95%; 2,048 ≈ 99%+. All estimates; SimpleStories alone is measured at 1.8 / 84.1 / 100%.
- **Download:** ~14 GB (TinyStoriesV2 1.1 GB + Cosmopedia stories 11.9 GB + SODA 0.9 GB + Gutenberg <0.2 GB). Fetch takes minutes at the ~74 MB/s seen in `d640-tinystories-pilot-20261118/*.fetch.log`. Filter + tokenize ~1 h (estimate, scaled from today's FineWeb-Edu run: filter ~27 min, tokenize ~13 min for 3.73B tokens, from file times in `fresh-run-20261119/filtered/` and `bins_fwe/`).
- **Risks:** synthetic monotony (three GPT/Mixtral voices); a small world model (no facts); CDLA-Sharing share-alike; story evals built on SimpleStories-like openings will flatter it.
- **Expected to fix:** more stories that end cleanly with EOS, and dialogue turn-taking. It will not fix factual or explanatory prose.

### Option B: A plus short facts and short explanatory text (~4B unique tokens) — main candidate
- **Sources:**
  - Option A trimmed to ~2.2B
  - Simple English Wikipedia ~0.2B
  - Wikinews ~0.01B
  - FineWeb-Edu documents that already fit 512: ~0.40B, measured (34.3% of documents, 10.6% of FineWeb-Edu tokens)
  - FineWeb-Edu 512–2,048 documents, ~2.2B available (measured share 90.3% − 34.3% of docs), capped at 0.8B
  - Nemotron Fact-Seeking, non-STEM, capped at 0.3B
  - optional: oasst2/Dolly English human Q&A (<0.03B)
- **Human share:** ~35–40% (estimate).
- **Fit:** 128 ≈ 10–20%; 512 ≈ 70–80%; 2,048 ≈ 98% (estimate).
- **Download:** Option A + ~0.2 GB wiki + Fact-Seeking shards for the cap (a few GB; exact count not verified). Same order of time.
- **Risks:**
  - share-alike from Simple Wikipedia and Dolly
  - Fact-Seeking is templated Q&A; at more than 5–10% it may teach a quiz voice
  - the length cut on FineWeb-Edu biases toward short, listy pages; check boilerplate
  - the math filter's false rejects hit exactly this science prose
- **Expected to fix:** coherent short factual prose with endings, and less "textbook essay" drift than today's Cosmopedia-heavy mix.

### Option C: Today's fresh-run files, re-weighted (no download, ~6.7B unique tokens available)
- **Sources:**
  - same four token files
  - sampling weights changed: stories slot ~35%; FineWeb-Edu ~45%, weighted toward documents ≤2,048 tokens; Cosmopedia v2 ~15%; P2 (DCLM-Edu) ≤5%, or dropped to honour the "dirtiest source" decision
  - add the trainer's `--doc-start-frac` (commit 2036f9c4a) so a set share of windows starts at a document BOS
- **Human share:** ~50% by sampled tokens (estimate). The story slot stays 99.98% synthetic.
- **Fit:** unchanged per source (measured, §1). Weighted by the new shares, ≈ 2% / 50–55% / 96% of sampled documents (estimate). Token-weighted 512 fit rises from 15% to ~30% (estimate).
- **Download:** none. Re-weighting is a trainer setting; a length-bucketed FineWeb-Edu file would need one ~15 min re-tokenize (estimate).
- **Risks:** ~2.4 epochs of SimpleStories at a 35% share over 6.7B (estimate), so repetition; no new human stories; the P2 slot name is misleading.
- **Expected to fix:** more document starts and endings per step, cheaply. It is the right control arm against A, B and D.

### Option D: Larger human-written share (~4–5B unique tokens)
- **Sources:**
  - PG-19 + Standard Ebooks fiction, split at chapter, or at a paragraph boundary when a chapter is over 2,048 tokens: cap 1.5B
  - Gutenberg children's and short-story shelves split into stories ~0.2B
  - Simple English Wikipedia 0.2B
  - Wikinews 0.01B
  - FineWeb-Edu ≤2,048-token documents 1.5B
  - oasst2/Dolly English 0.03B
  - SimpleStories capped at 0.5B as the only synthetic part
- **Human share:** ~75–85% (estimate).
- **Fit:** 128 ≈ 3–8%; 512 ≈ 35–50%; 2,048 ≈ 90% after splitting (estimate). Split chunks end at a chapter or paragraph, not always at a story end.
- **Download:** ~12 GB for PG-19 + Standard Ebooks (count not verified). Splitting needs a new boundary script (~half a day of build work, estimate).
- **Risks:**
  - pre-1919 language (archaic spelling, "thee", period racism/violence)
  - chunk ends are not real endings
  - PG-19 includes some math and science books; filter per document
  - Standard Ebooks bulk terms not read
  - Common Corpus (already on disk) is **not** a good substitute: patents, legal and OCR noise
- **Expected to fix:** variety of voice and vocabulary, and less synthetic sameness. Tests whether human prose beats synthetic stories at this model size.

### Staging note (applies to all)
Train sequence length is 512, but the console attends over 128 tokens. A two-phase plan is likely best: a main phase on B or C with mostly whole units under 512, then a short final phase on units that fit whole in 128 (short stories, Simple Wikipedia stubs, short facts, short dialogue turns). Today only 1.1% of documents fit 128 (measured), so the console window almost never sees a full unit in training.

## 5. Spot-check log (where each number came from)
- Slot tokens/docs: `fresh-run-20261119/MANIFEST.md`. Filter classes: `fresh-run-20261119/filtered/{cosmopedia_v2,fineweb_edu_dedup,p2,stories}.stats.json`.
- Length and fit numbers: measured today from `fresh-run-20261119/bins/train_tinystories.bin`, `bins/train_instruct.bin`, `bins_cosmo/train_fineweb.bin`, `bins_fwe/train_fineweb.bin` (EOS scan; no hashing).
- Human PD rows/tokens: `d640-story-supply/frozen-v2/human-pd-clean.jsonl`; the lane result `lanes/t64-d640-story-supply/RESULT.md` says 556 / 120,892 (a slightly different count, probably supervised tokens).
- P2 = DCLM-Edu: `corpus_admission_p2_v1/ADMISSION.md`, plus the matching 789,952 count and the `21e89114` tokenizer id in `b-913l8-refresh/build_mix_8k_v2.log`. Matched by count and id, not row by row.
- Common Corpus 27.2B tokens / 3.22M docs: `agentic-working-corpus-build-20261117/manifests/d640_standard_refresh_v3.summary.json`. Its shape comes from a 100-doc head sample (my read).
- GameFAQs 34,947 docs / 139.2M tokens: `b-913l8-refresh/build_mix_8k_v2.log`.
- Fact-Seeking, GSM8K and SmolTalk fit figures: the open data map (§ "Exact 64-token fit").
- HF rows, sizes and licences: HF API and datasets-server, fetched 2026-11-19. PG-19 numbers: its HF card. Standard Ebooks CC0: standardebooks.org/about footer. Wikinews licence and status: web search (Meta RFC; Wikipedia article). Catalogue counts for Standard Ebooks and the Wikinews 2026 article count: **not verified**.
- Every per-option token budget, human share and fit for a new source: **estimate**, not measured. Measure first with the frozen tokenizer on a 10k-row sample of each new source, the way the open data map did.

## Addendum (lead, 2026-11-19 15:40 PST): stock names cause name drift
At the first checkpoint of the fresh run, 5 of 20 stories named a character in the opening and then switched to another name. The switched-in names were almost always Mia, Lily or Leo. In the SimpleStories slot, Mia appears in 9.8% of stories, Leo in 9.6% and Lily in 4.7%, while Tom appears in 22 stories out of 2.1M and Ben in 10. **Proposed for every option: consistent per-story name substitution** with a large, varied name list and matching pronouns. The model then has to carry the name forward from the text rather than recall a favourite. Scored with `experiments/t64_quality/panel_continuity.py`.
