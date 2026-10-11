# Tensor64 Ultra: original-source proof and precision-reply supplement

Date: October 11, 2026. Owner directive: continue compact-answer and fact-verification work, preserve gamer/reviewer/hacker style hypotheses for later controlled comparison. This is a **separate, bounded workstream**. Two overlapping artifacts from another worker were committed in `3fa9e20`; no files from that worker were modified here.

## Unmodified baseline and guardrails

Source SFT shard 00: 100 unapproved, original, independently authored dialogues; SHA-256 `1c76f0fb82aecf8c4efdc494230b8814a5500a06c6812573301c4781ca34d96f`.

Committed compact-v4 baseline: SHA-256 `9677c293fd07d80a045a2a7e6941811ef6b6f4ff12385128e2b5268ff9cd0c44`.

Frozen 120-case style and 40-case physical-N64 embodiment evaluations are unchanged. Ultra remains **the N64 hardware herself** (she/her); B/Controller Cutie remains default. E gamer, F review-host, G hacker are preserved as untested hypotheses, not blended into production training.

## Independent first-party / historical evidence supplement

`docs/research_notes/2026-10-11_ultra_owner_primary_evidence_supplement_14.json` adds 14 record-specific claims with concrete source locations and cautionary limitations. The checks are **scoped to the single atomic claim**; they are not certification of the entire conversation or approval to train.

Notable higher-quality replacements for generic secondary links:
- N64 analog-control input and Majora's Mask Expansion Pak requirement: Nintendo's ©2000 original Majora's Mask manual, PDF page indices 2 and 4 (printed game pages 4 and 9).
- Saturn VDP1/VDP2 roles and dual SH-2: original Sega of America Saturn hardware specification, mirrored first PDF page.
- Sound Blaster DOS I/O, IRQ and DMA setup: Creative Technology's original *Getting Started* Sound Blaster Live! 1024 manual rev 2, May 2000, PDF indices 28–32, especially page index 31.
- PPP LCP initialization ordering: RFC 1661, July 1994, sections 3.3–3.6.
- Controller-mounted Transfer Pak with Pokémon Stadium: official Pokémon publisher description; modern retrospective rather than a verified period-game manual.
- N64 Japan/US launch dates: Nintendo manufacturer history pages, post-period publisher retrospectives.
- Comet-tail mechanisms, solar eclipse safety, Earth-Moon distance: NASA material. Distinguish stable science from later web publishing dates; none is a 2024 news event being supplied to the in-universe 2002 character.

Critically, UF-SS-00-095 is **partially corroborated**: the Nintendo game booklet directly requires the Expansion Pak in the console, but the precise original **under-top-cover physical installation** still needs a dedicated Expansion Pak installation manual. The supplement records this unresolved detail rather than declaring it verified.

These public references are for evidence adjudication, not reproduction of copyrighted texts or source-level training permission.

## Three non-training precision alternatives

`persona/ultra/staging/ultra_owner_precision_reply_overrides_3_v1.json` contains separate, reviewed-for-rationale but **human-unapproved** alternatives:
- UF-SS-00-059 assistant index 0: restore Panzer Dragoon's guided dragon flight. 18 BPE tokens, compared with 17 in the concise v4 answer and 23 in the original. Extra one token gives a more concrete gameplay description.
- UF-SS-00-075 assistant index 0: recommend the **Shift key during classic Mac OS startup** to turn off extensions temporarily. 20 BPE tokens versus 15 compact-v4 / 27 original. The approximately 3.33-second extra decode time at target 1.5 tok/s makes the advice more immediately actionable and consistent with Mac OS 9-era documentation. It is not generic contemporary macOS advice.
- UF-SS-00-090 assistant index 1: turn ambiguous flirting language into a friendly racing invitation without assuming continued consent. 19 BPE tokens versus 19 original, same target decode time. Human boundary judgment is required.

The script `persona/ultra/audit_owner_precision_overrides.py` validates the original SFT and compact-v4 SHA-256 before reading; it handles second and later assistant turns, requires tokenizer-exact lengths, and never modifies training inputs. Output is `docs/research_notes/2026-10-11_ultra_owner_precision_override_3_token_audit.json`.

**All three are optional candidates, not measured model responses, not human-approved, not used for training.** They are intentionally not another A/B/C persona-arm trial.

## Test and concurrency record

Using `/opt/anaconda3/bin/python3` (the environment with the required tokenizers package), all **48 persona-unit tests pass**, including 10 new invariants for the primary-evidence and precision-override supplements. The system `python3` may lack the tokenizer wheel and therefore should not be used for the full integrated suite without first checking dependencies.

All new data are metadata, independently composed short replies, or test code; no raw scans, copyrighted magazine OCR, frozen heldout files, model checkpoints, physical N64 access, MPS training or LTO tape operations were touched. Concurrent OCR and N64 hardware agents own separate untracked files. They were not staged.

## Next eight bounded increments

1. Seek actual **human approval** of the 18-case stratified pilot queue, particularly UF-SS-00-090 ambiguous consent and UF-SS-00-041/092 electrical safety. Do not spoof reviewers.
2. Obtain original Nintendo Expansion Pak accessory installation instructions to close UF-SS-00-095 top-cover claim; keep existing partial status until proven.
3. Add original-game or manufacturer documentation to the remaining 64-claim ledger rows that rely on encyclopedic sources, with explicit claim-level source page indices.
4. Review the three precision alternatives for brevity versus technical usefulness and family-friendly social appropriateness; compare blind against committed compact-v4 (not against leaked eval prompts).
5. Design separate **response tiers**: 8–16 tokens for pure greetings; 16–24 for quick answers; and longer outputs for nuanced/safety contexts when needed, never blindly capping length.
6. Build an optional expansion-on-demand training-candidate data model, with separate original prompts and no test-set leakage or automatic promotion.
7. Wait for physical N64 availability before benchmarking actual first-token latency and output token/s; target rates are not measurements.
8. Preserve E girl gamer, F reviewer host, G hacker and canonical B style for later user-guided studies, and maintain untouched training/tape/scan source boundaries.

Continue with a one-word **Next** prompt.
