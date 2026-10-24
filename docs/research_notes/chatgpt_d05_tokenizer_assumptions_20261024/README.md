# ChatGPT thread d05: student tokenizer assumptions (10 turns, 10-24 3:21-4:32 PM PDT)

Task: `docs/research_notes/chatgpt_tasks_20261024b/d05_tokenizer_assumptions.md`. Full evidence (all 10 turns, every audit and receipt):
`/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/`. Disposition of each finding (accepted / rejected / open, after
re-reading the cited repo facts): `docs/research_notes/2026-10-24_chatgpt_queue_b_disposition_v1.md`, section "d05 findings".

Kept here (written by the ChatGPT thread, unedited; a proposal until the disposition table says otherwise):
- `tokenizer_assumptions_v1.md`: the 45 KB report (decision table, cheap CPU tests E0-E6, freeze list, claim matrix).
- `tokenizer_alignment_oracle_v2.md`, `turn-5.cross_vocab_prereg_v1.md`, `turn-10.real_candidate_audit_v1.md`: specs and audits.
- `turn-3 / 5 / 8 / 9 / 10 *.py` + `turn-10.real_candidate_receipt.json`: standard-library plus `tokenizers`/`regex` CPU drafts and a receipt.
  They read tokenizer JSON files only and write nothing but their receipt. Run as `python3 -I turn-10.real_candidate_admission.py
  --receipt out.json` from a directory that holds turn-5, turn-8 and turn-9 scripts (turn-10 imports them). Reproduced by t64-codesign
  10-24 ~4:3x PM PDT: 17/17 tests pass and the receipt's baseline and sensitivity blocks are identical.
- `turn-N.result.md`: the short handoff of each follow-up turn.
Left in the evidence folder only: the other turn-N audits (turns 3, 4, 6, 7, 8, 9) and receipts.
Evidence class of the scripts: synthetic text, toy tokenizers plus the four real tokenizer files. They say nothing about model quality.
