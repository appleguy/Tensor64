---
title: Teacher models: where things stand (updated report for the owner)
summary: Up-to-date teacher report as of 2026-10-25 1:50 PM PDT. Replaces the 2:17 AM owner report. One teacher scored on our own text panel, a second blocked by an unproven file lineage, three more not yet scorable, and the decisions that unblock the comparison.
---
Written 2026-10-25 1:50 PM PDT. It replaces [the 2:17 AM owner report](2026-10-25_teacher_benchmarks_and_next_steps_owner_report_v1.md), which is still right about the public benchmarks (read it for those) and stale about scoring. I ran no new web searches, models or GPU jobs for this. The numbers below come from the WRX80 scoring notes named in each section, re-read by me against those notes.

## Short answer
- **No teacher is chosen and nothing is frozen.** One candidate has a score, and that score is not clean enough to rank on.
- **Qwen3.5-35B-A3B-Base is scored** on our five-domain held-out panels: 0.818 bits per byte on the 2,499-document final set (lower is better). The scorer's per-document receipt checks out, but the proof that the training data and these test documents are disjoint, item by item, is missing, so the result is marked UNCLEAN.
- **Gemma 4 26B-A4B stays unscored.** The local four-bit file carries no record of which checkpoint it was converted from, and its hash differs from the public four-bit file, so I cannot call it the base model.
- **Nemotron, LFM2.5 and OLMo-Hybrid cannot join yet.** Nemotron fails the one-card fit check as staged. The LFM2.5 and OLMo-Hybrid files are not on the WRX80.
- **What decides the winner is unchanged:** a small Tensor64 student taught by each teacher against an identical student taught by none, per GPU hour. Scoring only shortlists. No student trial has run, and none starts without your go-ahead on the exact teacher screen and data.

## What has been measured
All of it on the WRX80, GPU1 (one RTX 4090, model fully on the card, at most 1,024 bytes per scored window), Qwen3.5-35B-A3B-Base as a Q4_K_M file. Source: [Qwen score note](2026-10-25_teacher_score_qwen_owner_retry_v1.md).

| Panel | Documents | Bytes | Bits per byte |
|---|---:|---:|---:|
| 499-document screen set | 499 | 2,588,362 | 0.8392 |
| 2,499-document final set, full | 2,499 | 8,661,677 | 0.8181 |
| Final set without the 79 flagged documents | 2,420 | 8,290,724 | 0.8182 |

By domain on the final set (full): books 0.902, question answering 0.912, recent encyclopedic 0.747, science 0.724, web-education 0.772. The 79 flagged documents are the ones that share 80 or more 13-word phrases with the main training corpus; dropping them moves the total by 0.0001, so they do not drive this result.

Do not compare these numbers with the 0.6698 in the earlier report. That figure came from a different panel (48 windows) and a different text mix.

Why UNCLEAN: the item-level proof that no test document sits in the training, selection, confirmation or lockbox data does not exist yet. The audit of the General training index reports 178 locked-evaluation hits (its second figure is 4). That does not invalidate a teacher-only score, because the teacher never trained on our data. It does mean no student result on these panels can be called clean until that receipt exists. Building that receipt needs the training lead's data indexes.

An earlier scoring attempt was stopped by the hardware-error guard (corrected PCIe events on GPU2). Under your ruling that corrected events are informational, the retry finished at 11:39 AM PDT with exit 0, finite scores, no guard stop and no fatal or uncorrected hardware errors. A follow-on 100-step training profile on GPU0 also finished (79,269 tokens per second logged, peak 8.65 GB); that is a training-speed fact, not a teacher fact.

## Where the other candidates are
| Candidate | State | What blocks it |
|---|---|---|
| Qwen3.5-35B-A3B-Base | Scored, UNCLEAN | Item-level disjointness receipt |
| Gemma 4 26B-A4B | Unscored | Local file's lineage is unproven (the base snapshot is present, but nothing ties this four-bit file to it); needs the conversion log or a fresh conversion from the base snapshot |
| Nemotron-3.5-Lightning-30B-A3B-Base | Not scorable on the GPU as staged | One-card fit check fails (677 MiB free against the 1.5 GiB gate) |
| LFM2.5-8B and 24B | Not started | Files absent on the WRX80; special-token rule still to choose |
| OLMo-Hybrid-7B | Not started | Files absent on the WRX80 |

The ranking rule you chose stays: 80% our own paired five-domain score, 20% Artificial Analysis v4.3.2. With one candidate scored there is nothing to rank, and no shortlist exists.

## What else changed since the 2:17 AM report
- **A blind grading of our earlier benchmark documents** (ChatGPT, re-read by me: all 108 quotes sit on their cited lines) found the old benchmark meets 3 of the 36 requirements of the new method, 17 partly and 16 not at all. That was expected because the old documents were written before you adopted the new method. The table is now the acceptance checklist for the new benchmark manifest.
- **Test-set overlap check** on the first training mix (interim): small counts of flagged items per public benchmark (for example 24 of 1,838 on PIQA, 13 of 2,376 on ARC-Easy, none on LAMBADA); most flags are short phrases. The final shard list is not scanned yet. Note: [containment note](2026-10-25_public_set_containment_q16_mix_v1.md).
- **The trial plan survives a PC restart on CPU evidence only.** The trainer saves every 15 minutes and obeys one host-wide pause file. The GPU drill and a shutdown-signal test have not run, and Windows does not relaunch a trial after a reboot. Note: [pause and resume plan](2026-10-25_trial_pause_resume_plan_v1.md).
- **The distillation draft (version 3)** now carries a rule fixed before any number is read: the smallest gain worth reporting is the larger of 0.010 bits per byte and three times the run-to-run spread, measured from control students trained without a teacher (default 5 seeds). Note: [distillation draft](2026-10-25_kd_prereg_draft_v3_loss_schedule_v1.md).

## Decisions for you (each has a default; none blocks other work)
1. **Approve the exact teacher screen and data for the freeze?** Default: Qwen3.5-35B-A3B-Base against Gemma 4 26B-A4B on the final set, the set without the 79 flagged documents as the headline and the full set beside it. Nothing freezes until you say yes.
2. **Gemma lineage:** ask the WRX80 lead for the conversion log, and if none exists, convert again from the base snapshot and re-hash? Default: yes.
3. **Stage Nemotron, LFM2.5 and OLMo-Hybrid on the WRX80?** Default: no for now; compare Qwen and Gemma first.
4. **Run the no-teacher control students first** (5 seeds, at least 3) on a WRX80 GPU through its lead, before any teacher arm? Default: yes; no cloud spend.
5. **Accept the minimum-gain rule** described above? Default: accept; I ask again only if the measured value pushes the gain above 0.030.
6. **Accept the 15-minute save cadence and the host-wide pause file?** Default: accept.
7. **The 79 overlapping documents:** report both versions, or redraw them? Default: report both, no redraw.

## Sources
[Candidates report](2026-10-24_teacher_candidates_report_v1.md), [public benchmark audit](2026-10-24_teacher_benchmarks_web_luna_v1.md), [fresh evaluation report (method)](2026-10-24_teacher_selection_v3_fresh_eval_report.md), [blind grades](2026-10-25_teacher_v2_vs_v3_blind_grades_chatgpt_v1.md), [v2 to v3 reconciliation](2026-10-24_teacher_v2_v3_reconciliation_v1.md). Gemma lineage assessment and checkpoint inventory (WRX80 side, read-only, 12:06 to 12:57 PM PDT): `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261025-002612-5e70/teacher_scoring/gemma_provenance_assessment.txt` and `benchmark_checkpoint_inventory_20261025.md`.
