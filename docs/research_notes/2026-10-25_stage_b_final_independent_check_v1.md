# Teacher-selection v3, final evaluation set (Stage B): independent read-only check (t64-codesign, 2026-10-25 02:0x-02:2x AM PDT)

Scope: the frozen Stage B set `/Volumes/NVM/Tensor64-Data/v3_eval_work/stageB_final/` (manifest 0ffd757a..., docs bc53d3cb..., receipt now 727c6958...). Nothing in that directory was modified; all work is in scratch (`tmp/t64-codesign/stageb_check/`) plus the files committed with this note. Labels: MEASURED-CPU = computed on the Mac from the files named, no model, no console; UNVERIFIED = not checked.

## 1. Structure checks (MEASURED-CPU, all pass)

| check | result |
|---|---|
| hashes | manifest and docs match the ledger entry (hash update 68bb3407); the receipt text changed only in wording |
| rows | 2,499 in each file; domains books 500, question-and-answer 500, recent encyclopedic 500, science 500, web-edu 499; ids unique and aligned between the two files |
| text and bytes | manifest text equals docs text; `bytes` equals the UTF-8 length and `sha256` equals sha256(text) for every row |
| duplicates | 0 duplicate sha or url inside Stage B; 0 shared sha or url with Stage A (499 clean) |
| clusters | books: all 500 from ONE Dolma shard (`public_library_1929_dolma-0002`, not among the training shards); question-and-answer: 12 sites, largest 42 docs (8.4%); web-edu: 457 sites, largest 7; recent encyclopedic: ONE site (en.wikipedia.org), dates 2026-09-24..10-25 (none before 09-15). A bootstrap that resamples documents treats 500 pages from one site as independent: use a per-page cluster for the encyclopedic arm |
| short documents | 63 under 1,000 B (books 13, question-and-answer 37, science 13), 0.50% of bytes: the headline score must be pooled bits over pooled bytes, not a mean of per-document scores |
| archaic/OCR gate (the training pipeline's own gate) | books 489 kept / 11 rejected (2.2%), question-and-answer 498 / 2, science 494 / 6 |

## 2. Containment against the training corpus (MEASURED-CPU, new, the finding that matters)

Question: do Stage B documents also occur inside the corpus a student would be trained on? Reference = all 326 JSONL shards in `/Volumes/NVM/Tensor64-Data/g4a_work/g4a_final/` (51 GB). MinHash in the receipt cannot catch a short excerpt of a work that sits inside a longer training book, so I used exact 13-word shingles (lower-cased, whitespace-split, the same unit the training decontamination tool uses, but every shingle instead of a one-in-eight sample).

Tool: `experiments/t64_quality/go/contain/` (new Go program, 8 tests pass). It keeps the small side (Stage B, 1,378,750 distinct shingles) in memory and streams the large side, so memory is proportional to Stage B, not to the corpus. Run: 12 workers, 1 min 54 s wall. Per-document output: `2026-10-25_stage_b_containment_flags_v1.csv` (the 279 documents with at least one hit; any document not listed has zero).

Result (distinct shingles of the Stage B document that occur anywhere in the corpus):

| domain | docs | any hit | 10 or more | 80 or more | 5% or more | 20% or more | 50% or more | bytes in docs with 80 or more |
|---|---|---|---|---|---|---|---|---|
| books | 500 | 184 | 136 | 71 | 94 | 54 | 31 | 14.8% |
| science | 500 | 71 | 36 | 7 | 23 | 6 | 3 | 2.1% |
| question-and-answer | 500 | 6 | 3 | 1 | 2 | 0 | 0 | 0.3% |
| web-edu | 499 | 17 | 8 | 0 | 2 | 0 | 0 | 0.0% |
| recent encyclopedic | 500 | 1 | 1 | 0 | 0 | 0 | 0 | 0.0% |
| all | 2,499 | 279 | 184 | 79 | 121 | 60 | 34 | 4.3% |

How I checked it is not a bug (the tool is mine, so I did not trust it):
- Self test: Stage B books scanned against themselves give 100% for every document, 0 for the other domains.
- Independent recount: for the eight most-contained books and the four most-contained science documents I opened the single reference line the tool named and recounted shared shingles with a separate Python set intersection. The counts agree exactly where one reference document supplies all the hits (science: 446 of 715, 425 of 725, 337 of 660, 172 of 465 on both methods). For books the Go total can exceed the single-line recount because several reference documents (chunks of one scanned work) supply hits (for example 753 of 777 from one line; 521 of 798 from the named line against 91% total).
- What the hits are: the same works in a different copy. Stage B book `v3_stageB2_books_0987` (a HathiTrust page) is 97% contained in `common_corpus0:zionismpatriotis00bran_1` (an Internet Archive scan); science documents are PubMed Central articles that the training mix also holds under OpenAlex identifiers; the question-and-answer hits are Stack Exchange posts present in the Dolma Stack Exchange shards.
- Hash collisions: 64-bit hash, about 1.4 million shingles against about 9 billion corpus windows gives an expected 0.0007 false hits in total; the exact recounts above confirm.
- Direction of error: exact matching misses a different OCR of the same page, so every number above is a LOWER bound on overlap.

What it means (HYPOTHESIS until a score exists):
- Any student trained on this corpus and then scored on Stage B has seen part of the books and science text. That inflates its absolute score on those domains and can favour whichever arm memorises faster; a knowledge-distillation arm and a plain-loss arm trained on the same data are both affected, but not necessarily equally.
- Teacher-only scoring (predictive likelihood of the candidate teachers) is not affected by this corpus; whether a teacher saw the same public-domain works in its own pre-training is unknowable here (UNKNOWN).
- Excluding the shard the books came from is not enough: the contamination is at the level of the work, and the same work is held in other shards under another identifier.

## 3. Recommendations (proposals for t64-training and t64-data, who own the freeze; I changed nothing)

1. Do not edit the frozen manifest. Add the per-document containment table as a sidecar and report every student result twice: full set, and the set without documents that have 80 or more shared shingles (about 80 documents, 4.3% of bytes). The 80 threshold is the rule the training pipeline already uses (10 sampled matches at one in eight), chosen before any student score exists, not tuned to a result.
2. Use the unflagged set as the headline for students trained on `g4a_final` or any corpus that contains these sources; keep the full set for teacher-only scoring.
3. If the books domain must stay 500 clean documents, redraw the 71 flagged book documents from the unused remainder of the same source with this tool as a pre-filter, and re-freeze with a new manifest hash (a decision for t64-training and the owner; it changes a frozen set).
4. Run the same tool on the training mixes of the planned student arms, not only `g4a_final`, once their shard lists are fixed (UNKNOWN: which corpus the v3 student arms will train on).
5. Per-page cluster for the encyclopedic arm and pooled bits over pooled bytes for the headline, as in section 1.

## 4. Not done / UNKNOWN

- No fuzzy (OCR-tolerant) containment; numbers are lower bounds.
- Stage A against the training corpus was not scanned in this pass.
- No score was computed on Stage B by me.
