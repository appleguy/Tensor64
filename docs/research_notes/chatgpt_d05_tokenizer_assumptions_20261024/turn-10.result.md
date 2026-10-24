# Turn 10: real Tensor64 8K/12K/16K tokenizer admission

**Critical correction:** Turns 7–9 found no **tracked-Git** 12K/16K tokenizer and treated candidate admission as blocked. The already-documented project asset directory actually contains **real Qwen-derived fresh8K, 12,288 and 16,384-token JSONs**, alongside the tracked historical frozen8K. These are actual tokenizer artifacts, **not trained student checkpoints**.

**On-disk SHA-256:**
- Historical frozen8K: `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`
- Fresh Qwen8K: `349c13e4a1e43d990416b5051eb938fc84954ea8cc4eb7687b04485e780904cc`
- Qwen12K: `f9dfeb3c0395198d51202312fca78744ac3056cfb138af46036dad471e17ba5e`
- Qwen16K: `69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a` (matches prior co-design review)

**Executed:** **17/17 CPU tests PASS** using these four existing tokenizer files on 13 synthetic English/Unicode documents, with both grapheme-greedy and semantic-lookback common-byte spans. No candidate-specific exclusions, special-target leaks, byte-roundtrip failures or 256-text-target overflows. Both policies scored identical **14,269 NFC source bytes**. Illustrative greedy token counts: frozen8K **6,228**; fresh8K **6,443**; Qwen12K **5,914**; Qwen16K **5,833**. The **81 fewer 16K vs 12K tokens (1.37%)** are fixture-specific compression, not model quality or N64 speed.

**Additional correction:** Historical frozen8K has **no normalizer + ByteLevel pretokenizer**; Qwen-family 8/12/16K has **NFC + Sequence pretokenizer**. Therefore **fresh Qwen8K is the matched builder-family control**, while old8K is the historical compatibility anchor. Runtime JSON reserialization converts each Qwen BPE merge string to an equivalent two-token array; all merge orders/content and the remaining parsed JSON match after that explicit representation conversion. Always pin original file SHA, not runtime serializer SHA.

**Task-local deliverables:**
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-10.real_candidate_audit_v1.md` (full-length red-team audit, actual hashes, stage-gated handoff)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-10.real_candidate_admission.py` (17 synthetic CPU tests using actual tokenizer artifacts)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-10.real_candidate_receipt.json` (full metadata, compression and provenance)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-10.result.md` (atomic short handoff)

**Still required:** independent builder/source-byte provenance, selected-train export/disjointness, a registered cross-vocab scorer, **teacher-fixed two-seed student training and quality**, head/input/Engram feasibility and measured N64 useful bytes/sec. Keep 16K a **conditional contender**, not frozen. All new outputs remained outside the repository; **no repository writes, commits, GPUs, model inference or private corpus access**.

STATUS: CONTINUE
