# D640 advanced training concepts research

Decision: rank actionable training changes for the recurrent core + MoE + Engram D640 run across (a) single-run resume/cooldown, (b) post-training, and (c) post-coherence; identify and implement the highest-readiness supported item without touching the live run.

Topics: core schedule/data (first-pass); router/z-loss/LR and Engram LR (first-pass); checkpoint averaging/curriculum (first-pass); teacher-scored KD/SFT (first-pass); post-coherence experiments (first-pass); implementation/launch readiness (first-pass).

Saturation: each topic requires two consecutive evidence passes that add no source changing its conclusion; also satisfy the research lane's three final search rounds and M1/M2 web review. Integration target: tensor64-lead, Beads t-train.27.

## Topic status update (pass 3, all still unsaturated)
- Recurrent stability / loop-depth MoE: deep; LOOM + sparse looped-MoE + RLT + recurrence scaling show architecture-level differences and tradeoffs; two no-change passes still required.
- Sequence curriculum / context: deep; 512 cooldown remains the actionable in-run switch; corpus bucketing curriculum is infrastructure-level and does not justify repacking live data.
- KD/SFT quality: deep; current token KD plus teacher CE remains strongest pre-existing path; separate VLM evidence suggests completeness filtering is important but is not direct D640 evidence.
- Router/Engram optimizer and data/LR schedules: first-pass; need more direct architecture-specific sources and D640 receipts.
- Averaging/curriculum/checkpoint changes: first-pass; must assess QAT/recurrent/MoE state alignment and matched-FLOP evidence.
- Implementation/launch readiness: deep; seq-len and grad-accum exist; coalesce flag not in checked-in trainer; no new patch justified; live patch acceptance unresolved.
