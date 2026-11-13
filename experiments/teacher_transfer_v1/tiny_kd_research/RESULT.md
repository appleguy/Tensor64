Incomplete: pass 13, scoped recurrent/quantized KD and teacher-memorization evidence added; 6 new URLs (92 unique; 1 failed open); no saturation.
Decision: text-answer SFT remains implementable; no teacher/default or vocab freeze; exact quantized recurrent/routed causal QA transfer, current Qwen/Nemo lineage/EOS/template/replay provenance, and heldout scorer/refs remain unresolved.
Integration: Pass 13 peer-mail sent to t64-answer-audit and tensor64-lead; Beads t-train.10.6 and b-tox.2 commented; fixed-95 seed-cluster CI gate unchanged.
M1: send.json sent=true/state=submitted; reply absent; M2 not fired; do not infer admission or completion. Synthesis: experiments/teacher_transfer_v1/tiny_kd_research/SYNTHESIS.md.
Existing landed research commits include e7bea2b5 and 9113fc3f; this pass commits only the scoped research paths; unrelated dirty paths preserved. Next-difficulty: 4.5 missing exact artifacts and refs; resume when supplied.
