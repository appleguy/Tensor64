# Turn 6: cross-vocab scorer freeze integrity

**Decision:** Keep Qwen-derived 16K provisional, with teacher-independent frozen 8K and 12K alternatives. The existing Q16 256-token reset scorer is not a byte-context-matched cross-vocabulary comparison.

**Mistake/gap corrected:** Turn 5 validated scores against a mutable in-memory plan but did not independently pin plan bytes, model checkpoint/head geometry, scorer source, seed or budget. Its equal 0.7 BPB mock also did not exercise a nonzero *byte-weighted paired difference*. Plan SHA256 is an integrity check **only against an externally preserved trusted digest**, not a digital signature or proof of model inference.

**Completed:** Wrote task-local `turn-6.freeze_contract_draft.py` and `turn-6.freeze_contract_audit_v1.md`, plus synthetic plan/envelope/receipt JSON. **13/13 synthetic CPU tests PASS**, including changed-plan, checkpoint, geometry, scorer, seed, tokenizer and budget rejections; duplicate JSON key detection; paired-document bootstrap; and a deliberate +0.2-BPB effect applied to one document to verify byte-weighted rather than document-mean aggregation. No weights, private data, inference, GPU or N64 used; fake checkpoint digests are explicitly labelled.

**Artifacts (outside repository):**
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-6.freeze_contract_audit_v1.md` (full-length analysis, limitations, experiment freeze design)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-6.freeze_contract_draft.py` (synthetic CPU draft, 13 passing tests)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-6.synthetic_plan.json`
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-6.synthetic_envelope.json`
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-6.freeze_receipt.json`
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-6.result.md` (this handoff, atomically published)

**Next:** register trusted source/checkpoint/scorer manifests, review literal EOS/NFC and byte-span contexts, run permitted real-tokenizer-only dry runs, then matched teacher-fixed 8K/12K/16K checkpoint evaluation and physical-N64 feasibility. No repository files changed; no commits. Work remains valuable.

STATUS: CONTINUE
