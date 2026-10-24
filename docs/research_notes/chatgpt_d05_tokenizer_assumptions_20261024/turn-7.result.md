# Turn 7: tracked 8K tokenizer admission and artifact SHA correction

**Decision:** Keep Qwen-derived 16K provisional; frozen 8K remains the teacher-independent CE control, with 12K as a live alternative. No student vocabulary is frozen.

**Turn-6 gap fixed:** Previous cross-vocab draft hashed Hugging Face Tokenizer.to_str() for a candidate, but a production scorer must identify the actual **on-disk tokenizer.json bytes**. For the repo-tracked frozen 8K, those fingerprints **differ**: file SHA-256 `1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66`, runtime-serialized SHA-256 `b2502f96b751569ff4a32fd01faa80f6f48816b4c10f5011d64097adb57ea1e6`. The parsed JSON objects match, so this is a serialization identity mismatch, **not** measured tokenizer drift.

**Next valuable step completed:** Read only the public/tracked Tensor64 8K tokenizer and exercised synthetic literal strings with the task-local cross-vocab scorer. **8/8 real-tokenizer admission tests PASS**: 8,192 vocabulary entries, BOS/EOS0, PAD1, UTF-8 roundtrip, NFC differentiation and literal-special handling. The toy corpus covered **6 documents / 20 byte spans / 759 source bytes / 758 NFC bytes**; 270/300/360-entry comparison tokenizers were explicitly synthetic, **not actual 12K/16K**. Added a source-file binding prototype with **12/12 CPU tests PASS**, detecting whitespace-only on-disk mutation despite unchanged parsed semantics, substituted tokenizer, bad runtime/probe hashes and invalid manifest fields.

**Artifacts (all task-local):**
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-7.tokenizer_artifact_audit_v1.md` (full-length corrections, freeze contract and handoff)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-7.tracked_tokenizer_preflight.py` and `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-7.tracked_tokenizer_receipt.json` (8 tests)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-7.artifact_binding_checks.py` and `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-7.artifact_binding_receipt.json` (12 tests)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-7.result.md` (this atomic result)

**Remaining:** Independently register trusted source-file digests, admit real 12K/16K tokenizer files when authorized, finalize EOS/normalization policy, then run paired teacher-fixed checkpoint quality and physical-N64 performance gates. No repo changes, commits, private data, weights or GPU inference.

STATUS: CONTINUE
