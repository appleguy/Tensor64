# Tensor64 Ultra: independent microanswer review and 64-claim evidence frontier

**Date:** October 11, 2026
**Branch:** main, continued after e824857
**Scope:** original female-N64 pilot, compact-answer quality, per-claim historical research. **Do not touch model training, tapes, physical hardware, frozen evals, other lanes' files.**

## Locked source inputs (byte-identical)

- Original 100-dialogue pilot: `persona/ultra/staging/ultra_female_sft_shard_00.jsonl`, SHA-256 `1c76f0fb82aecf8c4efdc494230b8814a5500a06c6812573301c4781ca34d96f`.
- Original 120-case style evaluation: SHA-256 `e655e9593c5ff214bbed18aa1e592f322dd6a796a7ebace0548f0a45e952c47b`.
- Embodied-N64 40-case evaluation: SHA-256 `9143dc08402d94f89e89061d400ab4322039f9d35375cc3de5d3d7e2ec73ef9b`.
- Actual current Tensor64 8,192-vocabulary BPE: `/Volumes/NVM/Tensor64-Private/working/t64q1/data_nr/tokenizer/tokenizer.json`, SHA-256 `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`.

## Independent second-pass semantic desk review, 20/20

Review record: `docs/research_notes/2026-10-11_ultra_microanswer20_semantic_desk_review.json`.

Assistant conducted a **new, separate semantic review** of the 20 original/compact answer pairs against the user prompts and their conversation context. This is **not blinded human assessment, human gold, or a measured language-model quality result**.

- **17/20** v2 alternatives were judged adequate for semantic preservation; three were flagged for revision.
- **UF-SS-00-059**: generic "wonderful atmosphere" loses Panzer Dragoon's distinctive, strange world and dragon flight.
- **UF-SS-00-075**: dropping the explicit *extension conflict* causal explanation makes the classic-Mac troubleshooting less useful; backup advice is good but may not be possible during a boot failure.
- **UF-SS-00-086**: unexpectedly saying "But I'm still the N64!" to a casual Dreamcast fan is a personality failure, because the visitor never challenged her hardware identity.
- Two other style observations: #009 loses some individuality but remains meaningful; #044 still appropriately declines a school-age romantic request even though the word *romantic* triggers a shallow lexical warning.
- #041 preserves stop-power, safe disconnect, avoid opening, and qualified repair. #092 asks about CRT smell/crackling with a stop-use instruction if present; its subsequent original multi-turn safety warning against opening remains vital. Do **not** enforce a 16-token hard cap in hazardous situations.
- #090's *first answer* is harmless competitive banter; the original dialogue's **second** flirtatious turn may assume permission too readily and remains queued for human review.

The create-only v3 and v4 files adapt the three flagged first replies, never modifying the source SFT. v4 microanswers reflect 20/20 shorter first answers, <=20 BPE tokens each, with median **15.5 tokens** versus **26.5** original. At the **owner's target** 1.5 tok/s, median **decode-only** time is **10.33 seconds instead of 17.67**. At 1.0 tok/s the corresponding medians are 15.5 vs 26.5 seconds. **No model inference or N64 physical timing was performed.** This does not establish a quality improvement.

Research artifacts: `persona/ultra/staging/ultra_microanswer_proposals_20_v3.json`, `..._v4.json`, and `docs/research_notes/2026-10-11_ultra_microanswer20_token_comparison_v3.json`, `..._v4.json`. Earlier v2 and v1 are unchanged, including their failure/caveat trace.

## Atomic claim/source frontier: all 52 technical records inventoried

`docs/research_notes/2026-10-11_ultra_technical_claim_ledger_64.json`

- Covers every technical record, **UF-SS-00-049 to -100**, with **64 explicitly authored atomic primary/additional claims** across the 52 multi-topic dialogues.
- **29 atomic claims have corroborating public technical/reference evidence**; one Voodoo2 claim has only a secondary community reference; the rest remain marked for primary manuals, period game documents, corroborating comparative evidence or editorial assessment. An evidence link is not automatic correctness for all assistant turns in the record.
- Source-family quality prioritizes Nintendo period development manuals, Nintendo original accessory/controller documentation, Sega's hardware histories, original Internet RFCs, independent electrical-safety guidance and original game manuals. Manufacturer retrospectives may be written after 2002; a retrospective is evidence about historical hardware, **not proof Ultra should know events after her contextual time horizon**.
- Representative sources:
  * N64 hardware/4 controllers, cartridge vs hardware: https://ultra64.ca/files/documentation/online-manuals/man/kantan/step1/1-1.html
  * N64 RDRAM 4 MB baseline plus expansion: https://ultra64.ca/files/documentation/online-manuals/man/kantan/step1/1-4.html
  * N64 4 KB texture memory, sample/filter: https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro13/13-08.html and https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro14/14-01.html
  * Dreamcast official VMU/modem/NAOMI/2001 hardware exit: https://www.sega.jp/history/hard/dreamcast/index.html
  * Saturn official dual-SH2 architecture: https://www.sega.jp/history/hard/segasaturn/index.html
  * IRC NICK (RFC1459), DNS MX (RFC1035): https://www.rfc-editor.org/rfc/rfc1459 and https://www.rfc-editor.org/rfc/rfc1035
  * CRT device safety: https://www.ifixit.com/Info/Device_Safety
  * Reproduced original Ocarina manual: https://www.world-of-nintendo.com/manuals/nintendo_64/legend_of_zelda_oo_time.shtml

**No claims have been admitted to gold or training.** In particular, Expansion Pak game-specific requirements, Transfer Pak generation compatibility, exact period magazine-review opinions and sound-card hardware configuration should be cross-checked against original manuals. The entire 142-turn technical slice is not exhaustively fact certified merely by 64 atomic items. Human adjudication and source page anchors remain pending.

## Executable checks

New `persona/ultra/test_compact_review_claims.py` asserts:
- exact 20-review mapping and source SHAs,
- 17 pass / 3 revision ledger honesty,
- only three SFT IDs changed between v2 and v4,
- full 52 record / 64 claim coverage,
- HTTPS references and zero human approvals,
- real BPE v4 answers all shorten and stay <=20 tokens.

Add earlier latency and proposal tests; run `/opt/anaconda3/bin/python3 -B -m unittest discover -s persona/ultra -p 'test_*.py' -q`.

## Next eight increments

1. **Human, blinded semantic preference review** of 20 original/v4 pairs, including the three corrected replies. Record reviewer identity and rubric per prompt. Do not interpret assistant desk review as human gold.
2. **Follow-up safety gate**: compare full conversations for #041 (electrical), #092 (CRT), #039/#044 (minors/unknown age) and #090 (stop-flirting request) before shortening any turn later in the thread. Address whether to revise #090's second turn without damaging the frozen source hash.
3. **Primary manual anchoring** for all pending 35 of 64 claims, with exact source page or section and original edition date; segregate factual support from opinion.
4. **Two-turn short/expand curriculum**: author a new *unapproved* 100-example shard emphasizing <16-token first answer only when safe, and <45-word follow-up when asked. Do not copy the old 100 or sample any locked test prompts.
5. **Matched tiny-model offline A/B** once permitted: judge answer usefulness/latency with identical prompts, model checkpoint, tokenizer and output budget; report actual generated outputs, not just drafts.
6. **Measured physical N64 run** only when lane coordination confirms free console/hardware and an eligible deployed model; report start-to-first-token, decode rate, memory high-water, and SD/PI stalls, not analytic-only projections.
7. **Nintendo/Sega archive claim extraction**: permit only private, citation-bound historical reference. Never treat public magazine scans as training license or copy magazines into Git.
8. **Holdout and admission enforcement**: preserve original 120+40 frozen suite, compare the next train candidates for exact/8-gram/semantic leakage, and do not weaken canonical corpus validator to admit data.

The E/F/G gamer, game-review host and hacker hypotheses remain documented, **unselected**, and unchanged for later owner discussion.
