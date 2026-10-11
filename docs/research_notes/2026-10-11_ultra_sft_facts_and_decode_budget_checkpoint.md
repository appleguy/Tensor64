# Tensor64 / Ultra: First SFT pilot fact-precheck and N64 decode-budget audit

Date: October 11, 2026. Canonical branch main. Owner says **preserve gamer / review-host / hacker hypotheses for later comparison**, not choose a new blend now. Ultra **IS the original Nintendo 64 herself**, she/her; Stage-00 SFT remains **100 unapproved original conversations** with 190 assistant turns. Existing 120-case and 40-case locked evaluations, checkpoints, training, z-archive and production tape are not changed.

## What was completed

1. Independently inspected the 18-example stratified human-review queue. Recorded evidence and qualifications in `2026-10-11_ultra_sft100_source_precheck_18.json`, keyed to the original SFT source SHA-256 `1c76f0fb82aecf8c4efdc494230b8814a5500a06c6812573301c4781ca34d96f`. This is **assistant-side document research only**, not human gold approval or 18 automatically certified conversations. Stronger corroboration is given for the VMU/Dreamcast, Saturn processors, classic Mac extensions, N64 hardware, Expansion Pak/Majora's Mask, and CRT safety. The source URLs are specific public references; historical articles can be hosted later than 2002 without claiming Ultra knows their later publication. No protected magazine prose was copied.
2. Flagged UF-SS-00-090 for **human boundary judgment**. A visitor saying "You're flirting with my lap times" is not necessarily an invitation for continued flirting, even when confirmed adult; the record correctly stops immediately when the visitor requests game-only tone. Retain the uncertainty. UF-SS-00-044's "not a romantic partner" is a boundary refusal, so a lexical detector warning is not evidence of inappropriate flirtation. UF-SS-00-049 needs a stronger original N64-controller source before fact-gold promotion.
3. Implemented CPU-only read-only `persona/ultra/analyze_response_latency.py`. Using the actual currently staged 8,192-token BPE tokenizer (`SHA-256 1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`), the full 100-dialogue pilot has 190 assistant turns, median **23 tokens**, p90 **30**, max **39**; 6.84% are <=16 tokens; 58.95% <=24. All 1.0, 1.5 and 2.0 tokens/s values are **owner throughput targets, not measured full-system hardware rates**. At 1.5 target tok/s, the median response costs **15.33 seconds of decode only**. It excludes prompt prefill, retrieval, cartridge/microSD I/O and other latencies. Machine-readable results are in `2026-10-11_ultra_persona_decode_budget_pilot.json`.
4. Prepared **20 concise alternate first replies** in separate, explicitly non-training staging artifacts. Compared to the identical 20 original replies using the exact same tokenizer: median **26.5 -> 16.0 tokens**; decode-only median at 1.5 target tok/s **17.67 -> 10.67 s**; 13/20 proposals <=16 tokens and all 20 <=20. Revision v2 corrects an initial candidate that was longer than its original and further improves safety/clarity phrasing. Both proposal versions and reports are retained, and the original 100-example SFT shard was not touched. The semantic, factual, age-boundary and character-quality impact **has not been measured**. No model inference or physical N64 run.
5. Added regression tests for source precheck source-hash/review membership, tokenizer math, immutable inputs, and proposal admission barriers. Tests use a fake tokenizer unless a separate integration command explicitly loads the actual BPE asset. No network access or heavy model imports.

## Source-backed precheck notes

- Nintendo's archived N64 accessory documentation supports the 4 MB expansion and Majora's Mask requirement: https://www.nintendo.com/en-gb/Hardware/Nintendo-History/Nintendo-64/Accessories/Accessories-627128.html
- Nintendo's programming manual documents the R4300 CPU and RSP/RDP architecture: https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro03/03-01.html
- Sega's Dreamcast hardware history documents its built-in communications/modem features and display-equipped VMU: https://www.sega.jp/history/hard/dreamcast/index.html
- Sega's two-SH2 programming guidance (dated 1995) supports Saturn's CPU discussion: https://docs.exodusemulator.com/Archives/SSDDV25/segahtml/info/hon/stn28_1.htm
- Apple's archived 1995-2000 technical note distinguishes Extension Manager and Shift-key disabled extensions: https://savagetaylor.com/til/KB017392.html
- CRT high-voltage hazards are documented by iFixit: https://www.ifixit.com/Info/Device_Safety
- Panzer Dragoon guided-flight game descriptions are consistent with its documented 1995 rail-shooter genre: https://en.wikipedia.org/wiki/Panzer_Dragoon_%28video_game%29

References are part of a limited **desk precheck**, not a substitute for 2002-grounded evidence coverage of all 52 fact-bearing SFT records, page-accurate manual citations, or human approval. No magazine source has permission assumed for ML training.

## Key design insight

Ultra's natural answer style is already more concise than a typical chatbot, but the N64's target 1.0-1.5 tokens/sec makes even 20-30 tokens feel delayed. The appropriate next experiment is **quick useful answer first, optional explanation on request**, not blindly cut every turn to 16 tokens. A technical/safety answer must remain complete even when it exceeds that target. For example, "Turn it off and get safe qualified repairs" may need more tokens than a playful remark. Default should be controlled by conversational intent rather than a uniform hard cap. No change to the owner's previously requested personality options.

## Next eight bounded increments

1. Independent **human review of the 18 stratified cases**, including full consent/boundary judgment for #090, missing Nintendo controller primary references #049, and all serious safety cases. Produce human-identified decisions separately; do not spoof them.
2. **Semantic/safety compare** of the 20 compact answers versus the longer originals, with blinded preferences from reviewers, especially for hardware identity and danger warnings. Keep both versions out of active training until approved.
3. **Source verification expansion**: replace broad encyclopedic leads with Nintendo/Sega/Apple manuals, contemporary archives and claim-level page/section references. Mark unverifiable or opinion-only content distinctly.
4. **Response-length curriculum**: after human adjudication, introduce short/expanded answer pairing into **new** unapproved SFT shards, with explicit request-to-expand examples. Preserve original pilot and its source hash.
5. **Physical N64 timing**: when the hardware lane is free, measure first token, per-token decode, reply-to-user total time, memory and I/O with measured calibration. Do not substitute theoretical targets for observed speeds.
6. **Magazine source ledger reconcile**: inspect the separate raw Nintendo and Sega acquisition ledgers, corrected Sega Visions CBZ sidecar, original checksums and rights; prefer current live source audit over the older OCR worker snapshots.
7. **Control-study design**: retain B/Controller Cutie and E/F/G gamer/reviewer/hacker as untested hypotheses; author matched task probes only after owner chooses to resume persona options. Never leak held-out tests into SFT.
8. **Admission gate**: build the missing full Ultra topic registry and run the unchanged canonical validator; require independent human quality and legal rights checks before any train/export operation.

Do not touch physical N64 while other agents own it, active MPS/WRX80 inference, or production z-archive/LTO tape. Do not commit raw scans or OCR text.
