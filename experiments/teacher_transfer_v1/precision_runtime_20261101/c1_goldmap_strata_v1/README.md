# Tensor64 C1 gold-token / first-hop BPM discrepancy audit

**2026-11-02, WRX80 CPU-only, HOST/UNCLEAN, C1 SCORING ONLY.** Does not load a teacher model, run CUDA, change Ultra checkpoint or student weights, or authorize student training.

## Why this was necessary

SCO-413 had a precise, legitimate blocker: previous real LFM-to-Ultra BPM aggregate receipts verified **582/606 direct gold matches** and **49 Ultra ordinary IDs with no inbound first-hop token**, but stored no per-row classifications to investigate the **24** failures or verify the byte/whitespace mask. The missing artifact was explicitly requested as private, numeric-only (no source text or model prompt leakage). This audit reuses complete original 660×128,000 BF16, Q8_0 and Q8_K_XL LFM native log-probability arrays, exact source tokenizer, frozen Ultra tokenizer, LFM→Ultra BPM map, original 660-byte selection mask, C1 binary request and row-index receipts, and the pre-existing SCO-414 V12 GPU-projection output. Each input is SHA256-pinned in the source and fail-closed on drift.

## Verified result

- Exactly **660 rows per model**, 606 first-byte-qualified each; original 26 contexts and scorer binary checked field for field, no original train/selection/lockbox role changes.
- **582/606** direct native teacher gold ID → Ultra gold ID matches, **24 mismatches** in all three model quantizations.
- Among the **24 mismatches**: **23** cases teacher gold token contains the Ultra gold piece as a proper byte prefix; **1** case Ultra gold piece contains teacher gold token as a proper prefix and requires teacher continuation. **22/24** begin with ASCII whitespace byte in both teacher and Ultra gold pieces (token-internal piece flag, not certified surrounding-context whitespace).
- **49 ordinary Ultra IDs** lack a first-hop inbound source token. This does *not* establish unreachable probability under general multi-source-token continuation.
- A genuinely independent CPU `np.bincount` first-byte projection matched the original SCO-414 V12 GPU projection (source SHA `5bd285ed8b329496751b71e5578ba3e72ec899b9893e8f31ea1ece8e3659eb3b`) to **max absolute error 3.7403413699621524e-13** across 660 rows × 3 models × 258 byte events. Full 128K source log-probability mass error max **5.777541225437943e-7**; PAD1 received exactly zero.
- Qualified rows with first-hop residual over 0.005: **2 per model**. BF16 Ultra gold rank ≤32: 517/606; Q8_0: 514/606; Q8_K_XL: 517/606. These reproduce the original aggregate calibration.
- Full scope: original BF16+official Q8_0+Unsloth Q8_K_XL, **1,980 private numeric rows**. Source-family group counts and failure-class metrics are in the aggregate report; no raw C1 prompt/answer text, token glyphs, model weights, or logits are copied into Git/Paperclip.

## Exact paths, hashes, and readback

WRX80 original newly created private outputs:

`F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\CPU_C1_GOLDMAP_20261102_01\`

- `UNCLEAN_C1_PRIVATE_GOLDMAP_ROWS_V1.jsonl`: SHA256 **`378cae79ff52da2d5932612ab4b33356d096979a17b8601bf6ed68ec7b4d6e04`**. Private numeric row IDs, token IDs and scores. Never print/export raw rows.
- `UNCLEAN_C1_AGGREGATE_STRATA_V1.json`: SHA256 **`1aa63ec2e37ab4ce1db4f784573ccc773adb01b072734f024aeef1caf3b80b34`**. Aggregate-only reporting.
- Original 660-byte mask SHA256 `499d4cec57f5b623265bdd87b26cb5d01528e54d1b3d50c51c921b32f242b680`, copied directly between authorized private hosts because WRX N: mount returned WinError58. Its bytes were independently rechecked, not reconstructed from `scoring_eligible` (639 ≠ 606).
- The two new artifacts were securely copied to the **existing private source-scoped directory** on the Mac Pro with owner-only permissions (0600), without modifying existing files:
  `/Volumes/NVM/Tensor64-Private/working/teacher_instruction_transfer_20261101/REAL_LFM_POSTTRAINED_BF16_C1_20261101/PROJECTED_C1_258_EVENTS/`
- The new independent NumPy-free `verify_goldmap_receipt.py` returned `INDEPENDENT_GOLDMAP_READBACK_OK` on **both** hosts, checking 1,980 private rows, each matched model/source key set and published counts/hash. All original readback hashes matched after transfer.

## Reproduce, scope, and retirement

Native WRX80 venv (CPU; no CUDA launch):

`E:\z-build\venv-teacher-bakeoff\Scripts\python.exe N:\AI_Coding_Projects\Tensor64\experiments\teacher_transfer_v1\precision_runtime_20261101\c1_goldmap_strata_v1\c1_full_logit_goldmap_audit.py --out F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\CPU_C1_GOLDMAP_20261102_01`

The output is write-once: the exact command refuses to overwrite results; select a new versioned directory and update the pinned local mask path to rerun. Verify via `verify_goldmap_receipt.py --dir <private-output-directory>`. The private source files and output remain retained until **at least November 30, 2026** for campaign reconciliation, no automatic deletion or promotion.

**Limitations:** First-hop BPM is only an approximation for student tokens requiring multiple teacher tokens; the 23/24 teacher-piece-longer cases also demand correct student BPE canonicalization and conditioning. The original C1 scorer lacks surrounding-context whitespace bytes, so the flags here are for *decoded gold-token pieces only*, not full surrounding context. This is a scoring study on an **UNCLEAN C1 panel** that remains **unauthorized for student training**. The study cannot show student answer quality, source-family/semantic disjointness, N64 runtime gains, or exact general-case likelihood.

## Actionable next experiments

1. Use the **23 teacher-longer** cases as a small first target for a byte-prefix conditionalization/canonical student token identity oracle; separately the **single student-longer** case for explicit teacher multi-token completion. Measure normalized gold probability difference under general-case likelihood on source-qualified scoring rows, not C1 student training.
2. Use the 22 whitespace-prefixed cases to test LFM/Ultra ByteLevel pretokenizer offsets and within-token canonicalization. Do not change the original 606-mask based on token-piece flags alone.
3. Track 49 unreachable Ultra IDs as no first-hop inbound mapping, not necessarily unreachable under a whole-continuation scorer. Preserve native EOS `124900` separately from Ultra EOS0, PAD1 remains forbidden.
4. For student-quality inference, maintain the frozen Ultra control, preregister any new scorer correctness/throughput and require independent clean training/validation roles. Shared-window KD gain at reset tokens is not a justification for a new tokenizer.

Paperclip: SCO-413 adapter investigation, SCO-396 Lead, SCO-414 Training. This audit is intentionally private and uses no agent model/inference slot.
