Incomplete: pass 6, one-seed SFT readout shows mechanical stop/loop gain but poor answer relevance/correctness; audit before further training

Reported chat1m seed1996 SFT (2 epochs, LR 1e-4, 23,074 records) has EOS stop 91.3% vs 0.7% baseline and loop 0% vs 1.3% under rep1.3 greedy, but one Sabi judge reports relevance 25.2%, correctness 1.2%; training seat says fluent but mostly off-question. DeepSeek judge, κ, paired CI pending; another `sft_panel_x` run stopped early. No raw generations/report is in repo and 30 items/71 turns is not shown to match the frozen 20-prompt/2-reader `PREREG.md` gates. Thus A is promising mechanically, not an overall quality pass.

Recommendation: keep A (assistant-only SFT, LR1e-4, two epochs for this baseline) and do not add D absent a confirmed loop failure. Do not scale the current store until the existing two-reader gate and grounded-answer data quality/admission are resolved. Ticket's three paired shard sizes remain required later. Full evidence: `SFT_RECIPE_RESEARCH.md`; local pass ledger `RESEARCH_LEDGER.tsv`.

Pass 7 evidence (`90badeae`): four opened primary sources on low-scale instruction tuning/data selection add no matched A/B/C/D comparison or justified label-dose optimum. They reinforce quality/admission gates, not scaling the unverified 1.19M supply. Full details and limitations: `SFT_RECIPE_RESEARCH.md`; opened sources: `SFT_RECIPE_SOURCES.tsv`.

Pass 8: the second-judge report adds positive paired coherence/relevance gains but coherence κ=0.44 is below frozen PREREG κ≥0.60; correctness remains near-zero, loop status conflicts with the earlier report, and paired-seed/BPB gates remain incomplete. Keep A first; do not promote, scale or add D until frozen reread, loop reconciliation, seed 1997, BPB, and admission/rights resolve. Details: `SFT_RECIPE_RESEARCH.md` §Pass 8; Beads comment `44f7f056`.

Pass 9 clarification (`b-913l.3` comment `2d21da1c`): reported EOS 91.3% / loop 0% are metrics on the same 71 panel outputs, separate from stopped `sft_panel_x`; loop conflict is resolved. Stricter DeepSeek coherence clears alternate threshold, but κ=0.44 still means frozen PREREG judge disagreement/reread; seed1997, BPB, labels and data rights/admission remain missing. See `SFT_RECIPE_RESEARCH.md` §Pass 9.

Pass 10 adds no matched evidence for B/C or 100M chat dose saturation. Staged instruction training and reasoning-data repetition are cross-scale/task-specific; generic low-resource LR defaults (5e-6–5e-5 in a 2026 review) lower confidence in treating 1e-4 as universal but do not overturn the local owner amendment or pilot. Keep 1e-4 for a clean paired A replication only after current gates clear; any LR sweep is separate and paired. See `SFT_RECIPE_RESEARCH.md` §Pass 10.

Pass 11: primary UL evidence exists (dialogue seq2seq and GPT-2 175M/345M generic text), but it is adjacent rather than matched; local A reports zero loops. D stays conditional on a clean paired residual-repeat failure, with a single preregistered UL intervention; no EOS reweighting evidence. See `SFT_RECIPE_RESEARCH.md` §Pass 11.

Incomplete: pass 12, synthesis decision written; M1/M2 Extra High Web rounds and paired-seed/frozen-gate integration remain outstanding

Best answer: use A as the first recipe only after rights/admission, grounded-target quality, and frozen evaluation gates clear: assistant-only loss including true terminal EOS, complete packed records with boundaries, fresh AdamW, local amendment LR 1e-4 and two epochs. Measure 0.25M/0.5M/1.0M/full eligible labels as checkpoints, not presumed saturation points. Do not add anti-loop loss absent a clean residual-loop failure; defer B/C. No GPU work was run. Evidence and pilot proposal are in `SFT_RECIPE_RESEARCH.md`; sources in `SFT_RECIPE_SOURCES.tsv`.

The remaining decision-critical evidence is seed 1997 plus frozen per-seed quality/stop/loop/BPB gates, judge reread for κ=0.44, and admitted-data/rights audit. The reported seed-1996 panel is not a promotion result. M1/M2 Web rounds remain outstanding; see integration item `b-913l.3` and training-seat mail history.

M1 Extra High draft queued after T1–T6 first-pass coverage: `/Volumes/NVM/AI_Agent_Runtime/web-runs/queue/t64/01-t64-r-sft-recipe-draft.md` (29 opened source entries). Beads `b-913l.3` and training seat `t64-tok-sonnet` were notified. M1 response/gaps not yet received; do not mark M1 reviewed or fire M2 until the synthesis decision and M1 gap review are folded in.

T3 follow-up (`fddb76a1`) found low-scale Pythia 70M–410M instruction/domain midtraining and 100M/140M curriculum evidence, plus a 630M/2.99B LR-dependent data-mix reversal. None tests decay-tail conversational labels versus post-hoc chat SFT; B is plausible but not established. M1 remains queued without a reply; automated pump currently reports NVM unavailable, and the direct pump attempt dispatched nothing. M2 still outstanding.

Scale-matched CLASS-IT full-text audit (`5d457590`) qualifies the abstract summary: 100.68M/140.23M decoder-only answer-only SFT used LR 2e-5 and 10 epochs; merged data had the top fine-tuning aggregate median, sequential IT had tighter variance and better combined task score. Evaluation does not test free-form chat stop/loop. Total opened source entries now 34; M1 brief was queued with 29.

T5 follow-up (`0c505c8e`): a 1B openPangu study with a 7B same-tokenizer teacher reports teacher-response-logit KD improving its benchmark average by 3.27 points over curriculum SFT. It is not plain SeqKD and does not assess ~100M general chat stopping/loops; keep C as a later, higher-cost comparison. Opened source count: 35; M1 draft remains queued and its gaps are not yet reviewed.

Prepared the required final Extra High brief in `experiments/g2b_sft_design/briefs/FINAL_BRIEF.md` (commit `a850e16d`); it is intentionally not queued until the M1 reply/gaps are reviewed. M1 draft remains at `queue/t64/01-t64-r-sft-recipe-draft.md` (29-source snapshot), with later source updates committed through `0c505c8e` (35 opened sources total).

M1 dispatch was still behind an active unrelated Web turn; because the Beads integration is P0, the queued draft is now tagged `Priority: P0` and recopied exactly from the repo brief (`4a1f9995`). It remains queued; the pump's current P0 send is another lane. The final brief is prepared but M2 must wait for M1 review.
