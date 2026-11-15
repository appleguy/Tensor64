# Long-run data audit (b-913l8.8)

Scope: the admitted mix of the live retro run (`mix_manifest.json`, bins sha-identical on WRX80 and the M5 Max copy audited here). Live run and bins untouched. Everything ran on the M5 Max (CPU). Raw outputs: `data_audit/`. Tools: `audit_minhash.go`, `data_audit.py`, `drop_check.py`.

Method: 100 docs per source, `numpy default_rng(1996)`, encoded then decoded with the frozen `tokenizer.json` (round-trip exact for 500/500). Heuristic flags are regex/ratio checks, not a classifier, so treat them as upper bounds on junk. Near-duplicates: 128-perm MinHash over 5-word shingles, 16x8 bands, verified at >=103/128 (about Jaccard 0.8), over **all** 2,218,288 docs of the five sources. Eval overlap: word 13-grams over all docs of every source, and token 13-grams (frozen tokenizer) over every train/val bin. Eval sets: fixed95, loop95, blind128, panel391, heldout200 and the 20-prompt G2-B review panels (gate, reserve, diagnostic, sampler-selection, 15 EOS prompts); each question, each reference/answer and question+answer is an n-gram source.

## Per-source table (sample of 100 each; near-dup and overlap columns cover the whole source)

| source | docs | mean tok/doc (sample) | non-English (sample) | markup/boilerplate/junk flags (sample) | any flag (sample) | near-dup within source (docs, %) | near-dup with another source (docs, %) | word 13-gram eval overlap (docs) |
|---|---|---|---|---|---|---|---|---|
| retro admission (slot fineweb) | 34,947 | 3592 | 0/100 | url_dense 11, ascii_art_rule 6 | 17/100 | 43 (0.12%) | 0 (0.0%): none | 0 |
| Cosmopedia v2 | 273,982 | 819 | 0/100 | markdown_markup 1, ascii_art_rule 7 | 8/100 | 6 (0.00%) | 0 (0.0%): none | 0 |
| FineWeb-Edu dedup | 568,611 | 690 | 0/100 | markdown_markup 2, url_dense 1, boilerplate_phrases 1 | 4/100 | 16 (0.00%) | 5,062 (0.9%): dclm_edu 1,748, p2 3,693 | 0 |
| DCLM-edu | 551,796 | 1017 | 1/100 | ascii_art_rule 1 | 2/100 | 132 (0.02%) | 64,888 (11.8%): fineweb_edu_dedup 1,748, p2 63,519 | 0 |
| P2 replay (slot instruct) | 788,952 | 1239 | 0/100 | boilerplate_phrases 4 | 4/100 | 187 (0.02%) | 66,845 (8.5%): dclm_edu 63,531, fineweb_edu_dedup 3,693 | 7 |

Sample docs that are near-duplicates of a P2 doc: retro admission (slot fineweb) 0/100, Cosmopedia v2 0/100, FineWeb-Edu dedup 2/100, DCLM-edu 12/100.

Non-English: the one DCLM hit is an English vet-journal abstract with author-initial clutter (false positive); true non-English share in all five samples is 0/500. The English filter (`isEnglish`, >=97% ASCII) works. Junk is low in every acquisition source (<=8/100); the retro source is the dirtiest (17/100: GameFAQs URL header lines and ASCII-art rules, which are format, not noise, but they are the only recurring markup).

## 3 example bad documents per source (sample excerpts, tokenizer round-trip)

**retro admission (slot fineweb)**
- line 3072 [ascii_art_rule]: `https://gamefaqs.gamespot.com/gba/930370-final-fantasy-vi-advance/faqs/46964 F I N A L F A N T A S Y V I A D V A N C E Guide Written and Compiled by N`
- line 8021 [ascii_art_rule]: `way to the right. You may want to wait until they're on the right so it's easier to jump on them. Collect the Throwing Item Bag, and drop down. Ignore`
- line 9680 [url_dense]: `https://gamefaqs.gamespot.com/n64/197771-the-legend-of-zelda-ocarina-of-time/faqs/3505 SHOPS OF HYRULE VERSION 1.6 This FAQ was written by Cyber Preda`

**Cosmopedia v2**
- line 10743 [ascii_art_rule]: ` 5.2 The Role of Portraiture in Public Spaces /  / In this section, we will delve into the complex world of political portraits displayed in public spaces`
- line 14043 [ascii_art_rule]: ` Course Unit: Introducing Inspiring Female Celebrities /  / Lesson: Emma Watson - Actress, Model, and Activist /  / Have you ever heard of Emma Watson? She's `
- line 16231 [markdown_markup]: `**Cooking Enoki Mushrooms: A Comprehensive Guide** /  / Welcome to this extensive tutorial on cooking Enoki mushrooms! If you're new to the concept of coo`

**FineWeb-Edu dedup**
- line 63718 [boilerplate_phrases]: `Centrifugal Force : Examples In Daily Life / Posted Date: 27-Feb-2012 / Suryakant Laxman Raut / We come across many scientific application in daily but we d`
- line 99840 [url_dense]: `During a pelvic exam, a doctor visually and manually assesses a woman's reproductive organs. You might have a pelvic exam as part of your regular chec`
- line 366937 [markdown_markup]: `Hetman of Ukraine / |Hetman of Ukraine / |Residence||Hetman Palace, Kiev| / |Nominator||Congress of Bread Producers| / |Inaugural holder||Pavlo Skoropadskyi| / `

**DCLM-edu**
- line 149849 [ascii_art_rule]: `Portfolio Inquiries /   • What is the difference between 'Margin' and 'Cash' Accounts? /     A Margin account is an account where an investor only needs t`
- line 482318 [non_english]: `Comparison of NT-pro-BNP Concentration in Cats with Acute Dyspnea From Cardiac or Respiratory Disease / ACVIM 2008 / P.R. Fox1; M.A. Oyama2; K. MacDonald;`
- line 196829 [; near-dup of a P2 doc]: `assessment of sustainability of our forests /  / Southern Forest Resource Assessment /  /  / Public Meetings /  / Preliminary Questions /  / Assessing the long term vit`

**P2 replay (slot instruct)**
- line 90433 [boilerplate_phrases]: `From: A.R. Martin, The Ecologist, More from this Affiliate / Published August 8, 2013 11:24 AM /  / Kill a Rat, Save an Ecosystem /  / Worldwide, invasive alien`
- line 101247 [boilerplate_phrases]: `ATJ Guide for Managers /  / This guide contains a checklist for implementers of the Access to Justice Principles. Technology changes frequently. Each year`
- line 209407 [boilerplate_phrases]: `Insights EDU /  / THRIVE – VR Medical Training With Volumetric Professionals /  / Alternative Text /  / Puk Franswa | Communications Adviser | 4DR Studios /  / 18 Jun`

Caveat: the retro/DCLM/FineWeb excerpts above are mild (a boilerplate-ish header, a table, a URL block); no sampled doc was garbage. Examples for dclm_edu/fineweb_edu_dedup beyond the flagged ones are the P2 near-dups, which are well-formed text that the run sees twice.

## Overlap with eval sets

Word 13-grams, every doc of every source (decontaminated sources first):

| source | docs with an eval 13-gram |
|---|---|
| retro admission | 0 |
| Cosmopedia v2 | 0 |
| FineWeb-Edu dedup | 0 |
| DCLM-edu | 0 |
| P2 replay | 7 (panel391 ids 289, 292, 81; heldout200 = panel391-181, -113, -128, -215) |

Token 13-grams over the full bins (frozen tokenizer); hits split into question-side and answer-side:

| bin | tokens | hits | runs | answer-side hits | question-side hits |
|---|---|---|---|---|---|
| train_fineweb.bin | 127,965,095 | 15 | 15 | 0 | 15 |
| train_instruct.bin | 852,324,658 | 49 | 22 | 38 | 11 |
| train_tinystories.bin | 1,133,307,456 | 12 | 9 | 0 | 12 |
| val_fineweb.bin | 1,021,034 | 0 | 0 | 0 | 0 |
| val_instruct.bin | 1,021,034 | 0 | 0 | 0 | 0 |
| val_tinystories.bin | 1,021,034 | 0 | 0 | 0 | 0 |

- Answer-side hits exist only in `train_instruct.bin` (P2): 38 token-13-gram hits against panel391 reference answers (items 289, 52, 167, 292, 189, 7, 181, 112, 81), i.e. the web passages the panel391 answers were written from are in the P2 replay. Real contamination, small: about 9 eval items. No fixed95, loop95, blind128, heldout-only or G2-B review-panel answer text is in any bin; val bins have 0 hits.
- Question-side hits (retro 15, tinystories 12, P2 11) are the 13-token string `The Legend of Zelda: Ocarina of Time ...` from a review/sampler question appearing in ordinary game text (title mentions), not leakage.
- Limit: most eval references are shorter than 13 words, so a 13-gram check on the reference alone cannot fire; question+answer concatenations are included to catch Q/A-formatted copies. admit.go's own 8-word shingle and key/anchor rules are the stricter check; they already ran on the three acquisition sources and retro.

## Defects found

1. **Decontam over-drop (fixed in `admit.go`).** The key/anchor rules drop 27-30% of general web docs: Cosmopedia 101,100 of 375,082 (27%), FineWeb-Edu 241,019 of 809,630 (30%), DCLM-edu 209,154 of 760,950 (27%); 551k docs, about 0.46B tokens at the sample mean tokens/doc. `drop_check.py` pulled 200 seeded dropped docs per source: **0/600 share even an 8-word n-gram with the eval item named in the drop reason**, 0/600 a 13-gram. Cause: items with one or two non-common key words (generic items such as "What did I tell you in our conversation last month?") fire `keywords+anchor` with need=ceil(0.5*1)=1, and one key bigram near an anchor fires `keyngram+anchor`. This is wasted data, not a leak, and biased toward topics near the eval vocabulary (hardware, games, long-form how-to).
   Fix: `-minkeys` (default 3: an item needs >=3 non-common key words, else the keywords rule never fires) and `-minkn` (default 2: >=2 distinct key n-gram starts near an anchor). `shingle8` is unchanged. Test: `go test admit.go admit_test.go` (keyNeed table, distinctIn window/distinct counting). Re-run on Cosmopedia v2 with the same inputs: drops 101,100 -> 4,395 (all a subset of the old drops), admitted 273,982 -> 370,687 (+96.7k docs, +35%), word 13-gram eval overlap in the new admitted set 0 (`data_audit/cosmopedia_v2_minkeys3.receipt.json`). `-minkeys 1 -minkn 1` reproduces the old behaviour. Retro (GameFAQs) was admitted with the old rule; for N64 text the strict rule is arguably wanted, so it is not re-run.
2. **No near-dup check against P2 beyond exact + 64-token-prefix (`build_mix2.py`).** DCLM-edu has 63,519 docs (11.5%) and FineWeb-Edu 3,693 (0.65%) that are near-duplicates (Jaccard ~0.8+) of a P2 doc, left in the mix on top of the 61,933 + 254 exact/prefix drops; DCLM and FineWeb-Edu share 1,748 more. Estimated 67k docs, about 67M tokens (6% of the tinystories slot), seen twice (P2 at 1.06 epochs plus the web copy). `data_audit/mh_dups_in_p2.tsv` lists them (`src<TAB>line` in the admitted jsonl). Within-source near-dups are negligible (<=0.03%). Not fixed in code: it belongs in the mix builder and changes bins.
3. **P2 holds the source passages of ~9 panel391 answers (see above).** Not an admission defect (P2 is replay); affects eval validity for those items.

## Recommendation

- Live run: **no data change needed at the next checkpoint, and no stop.** No eval leak outside P2, 0/500 non-English, junk <=8% (acquisition) and the two defects cost data quantity, not correctness. The run keeps 1.40/1.06 epochs of tinystories/instruct.
- At the next planned restart (the D640 + 8K rebuild is already pending, so the bins are rebuilt anyway), rebuild the acquisition slot with the fixed admission: re-run `admit` with the new defaults on the three raw jsonl sets (Cosmopedia measured +96.7k docs, about +79M tokens; FineWeb-Edu and DCLM not re-run, up to about +0.38B more; tinystories epochs at the 3B plan 1.40 -> roughly 1.0-1.1), and drop the 67k P2 near-duplicates via `mh_dups_in_p2.tsv`. Net of the P2 drop, roughly +0.3-0.4B fresh tokens.
- Eval hygiene: exclude panel391 items 289, 52, 167, 292, 189, 7, 181, 112, 81 (and their heldout200 copies panel391-113, -128, -181, -215) from any scored comparison, or delete the 7 P2 docs at the next rebuild (about 8k tokens).
