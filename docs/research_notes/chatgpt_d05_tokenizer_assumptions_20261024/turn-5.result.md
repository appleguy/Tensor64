# Tensor64 tokenizer v3: turn 5 review and extension

**Recommendation:** Keep the Qwen-derived 16K tokenizer conditional, with 12K and the frozen 8K CE anchor still competing. Do not reuse the existing Q16 256-token-reset scorer as an unqualified 8K/12K/16K comparison: identical token limits provide different byte histories.

**Corrections:** The turn-4 tally combined **seven native CPU checks and one source-only check**, not eight Torch-executed checks. Its toy P1 discrepancy remains a constructed negative control, not a measured production defect. Canonical-token BPB, marginal decoded-string probability and teacher-cache probability mass are distinct.

**Completed next step:** Drafted a separate **NFC-canonical, fixed-byte-span, exact-once cross-vocabulary scorer policy**, plus a task-local implementation and synthetic receipt. **11/11 tests passed** after correcting one test-only variable typo. Three synthetic BPE tokenizers (270/300/360 rows) scored the **same 26 spans from 3 documents**, covering **1,180 original versus 1,179 canonical UTF-8 bytes**. Deliberately constructed mock NLLs produced **0.7 BPB in every arm**, validating byte-normalized aggregation, not model quality. Checks reject missing/duplicate targets, changed ID or tokenizer hashes, negative/NaN NLL, special-token targets, invalid UTF-8 cuts and context overflow.

**Task-local artifacts:**
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-5.cross_vocab_prereg_v1.md` (full-length protocol, limitations and handoff)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-5.cross_vocab_scorer_draft.py` (draft CPU-only validator, no model inference)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-5.cross_vocab_scorer_receipt.json` (11 passing synthetic tests)
- `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-152125-62e8/turn-5.result.md` (this handoff)

**Remaining:** Add immutable plan/checkpoint pins, review literal-EOS and split semantics, perform a real-tokenizer-only dry run with permitted inputs, and then matched checkpoint inference/training and N64 validation when independently authorized. Existing Q16 policy stays unchanged. No repositories modified and no commits made.

STATUS: CONTINUE
