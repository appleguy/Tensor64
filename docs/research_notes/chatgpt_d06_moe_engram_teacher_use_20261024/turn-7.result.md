# Turn 7: source-audited prime ROWS12 acceptance contract

**Review of turn 6:** The effective prime counts and last-LBA arithmetic are correct. The missing high-value detail was an **exact, testable compatibility proof and non-destructive implementation path**: the existing composite-ROWS12 build has historical physical evidence that must **not** be silently changed to represent prime-trained model weights.

**Why the defect matters:** `EngramV2.next_prime` instantiates `[1,179,649, 1,966,123]` rows/head, while `x5v6_engram_real.h` computes C hashes modulo `[1,179,648, 1,966,080]`. For any 32-bit mixed hash `H`, the nominal and prime row indices coincide **iff `H < nominal_modulus`**, because these modulus pairs are coprime and their products exceed `2^32`. Assuming uniform hashes (**analytic assumption, not measured**), **99.9725% of bigram and 99.9542% of trigram row IDs differ**. An exporter that only adjusts image length or codec is therefore invalid.

**Next valuable increment:** Created `turn-7.prime_g0_numeric_and_patch_contract_draft.md` (full-length analysis, proof, exact expected hash/row/LBA vectors, adversarial negative controls, and an **additive** `X5V6_ENGRAM_ROWS12_PRIME` profile handoff) and `turn-7.g0_prime_witnesses_DRAFT.json` (3 synthetic triples × 8 heads, raw32/legacy/prime row and target SD-sector locations; SHA-256 `e411cc51742114d1e249af3fe861b24fe11a62127c67ddc004e40f616cb968c3`). Correct prime bank remains **838,876 sectors, 429,504,512 bytes, LBA 8192–847067**.

**Source audit:** verified `engram_v2.py`, `x5v6_engram_real.h`, X5v6 builder and test paths, plus the existing base-only C parity test. Keep old `--engram-rows12` and its historical receipts unchanged. The proposed prime profile needs *separate* C constants, compiled test vectors, builder/manifest geometry, real checkpoint table-shape check, Q16 tokenizer/sentinel/left-context freeze and trained SOL11 export validation. The current Q16 **dense CE head-screen remains independent** and should not be blocked by this Engram-only issue.

**Work performed:** read-only repository inspections and isolated integer arithmetic; task-directory Markdown and JSON drafts only. **No repository edits or commits, no model/checkpoint reads, no tests, GPUs, teacher scoring or physical console work.** C/ROM parity and post-export BPB remain open.

STATUS: CONTINUE
