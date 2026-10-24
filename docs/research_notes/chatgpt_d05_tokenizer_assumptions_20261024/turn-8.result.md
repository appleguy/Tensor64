# Turn 8: cross-vocabulary scoring boundary correction

**Decision:** Keep frozen 8K as teacher-independent CE anchor, 12K as challenger, and Qwen-derived 16K **conditional, not frozen**.

**Turn-7 gap:** Earlier fixed-byte scoring split at Unicode **code-point** boundaries. That can bisect an extended grapheme such as a joined family emoji, a letter plus combining grapheme joiner, or CRLF, **even when each resulting span is independently NFC-stable**. Identical byte denominators and a valid tokenizer roundtrip did not establish an unbiased text-context boundary.

**Completed next step:** Wrote full audit and a task-local **UAX29 grapheme-aware byte-span scorer draft**. **14/14 synthetic CPU tests PASS** with one real tracked frozen-8K tokenizer and three *tiny toy* tokenizers (270/300/360 entries), using six deliberately adversarial public-literal documents. The old scalar splitter broke graphemes in **3/6 contrived documents**; the new splitter broke **0/6**. The common **192-byte diagnostic cap** produced **24 spans, 4,038 raw vs 4,026 NFC bytes**, and kept every verified text-token count under the 256 target cap. Oversize graphemes, literal special-token targets, invalid Unicode and non-roundtripping tokenizers fail closed. **3/6 is not a natural-corpus failure rate.**

**Task-local artifacts:**
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-8.grapheme_scorer_audit_v1.md` (full-length analysis, proposed freeze contract, caveats and handoff)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-8.grapheme_span_proof.py` (14 passing CPU tests)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-8.grapheme_receipt.json` (exact counts, test provenance, tokenizer SHA and Unicode/regex versions)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-8.result.md` (this atomic handoff)

**Remaining:** Pin actual 12K/16K tokenizer artifacts and grapheme-library build, preregister a common byte/semantic-span policy on allowed training-only text, and separately validate teacher-fixed paired quality, native-context useful bytes/s and physical N64 costs. The 192-byte fixture tests scoring integrity, **not conversational quality**. No repository file touched, no commit or inference.

STATUS: CONTINUE
