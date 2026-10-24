# Turn 9: Tensor64 tokenizer v3, semantic-boundary scorer audit

**Decision:** Do **not** freeze Qwen-derived 16K. Keep real frozen8K as teacher-independent CE control and 12K as an unadmitted challenger until matched quality and N64 evidence exists.

**Correction to turn 8:** Grapheme-safe fixed-byte spans can still reset in the middle of ordinary English words. A candidate-independent 48-byte lookback that prefers newline, apparent sentence endings or whitespace makes more natural cuts but can add model resets. The reset policy therefore changes the scored conditional distribution and **must be preregistered**, not selected after seeing 8K/12K/16K BPB.

**Completed next step:** Created a task-local semantic-lookback scorer sensitivity draft and full audit. **17/17 synthetic CPU tests passed** on 11 crafted documents using the tracked real 8K and three tiny toy BPE tokenizers. All arms scored the same **10,994 NFC bytes**. Greedy grapheme packing had **63 spans, 33 ASCII mid-word cuts**; semantic lookback had **65 spans, 7 cuts**. Neither measurement is a trained-model quality result. A *hypothetical* 12-nat penalty per independent reset would cause a **+0.0031494 BPB** policy-only shift from the two extra resets, proving why policy changes must not be confounded with student improvements.

**Artifact availability:** A scoped read-only Git inventory found the tracked frozen8K tokenizer and two identical **64-entry test fixtures**, but **no approved tracked 12K/16K tokenizer.json**. Private storage and other hosts were not inspected.

**Task-local outputs:**
- Full analysis and preregistration: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-9.semantic_policy_audit_v1.md
- CPU draft: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-9.semantic_cut_sensitivity.py
- 17-test receipt: /Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-9.semantic_cut_receipt.json

**Remaining:** Register real 12K/16K tokenizer source-file hashes; freeze one common-byte primary scorer and its sensitivity; run teacher-fixed paired checkpoint quality, native dialogue/decoded-byte efficiency and physical N64 head/input costs. Existing Q16 scoring was not changed. **No repository files touched, no commit.**

STATUS: CONTINUE
