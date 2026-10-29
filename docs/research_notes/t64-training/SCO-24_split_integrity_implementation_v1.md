# SCO-24 split integrity checker implementation

Date: 2026-10-28  
Scope: bounded training/data-integrity tooling only. No corpus payload, lockbox content, model, GPU, or training/scoring path was opened or invoked.

## Work delivered

Added `experiments/teacher_transfer_v1/split_integrity_v1.py` and synthetic tests in `experiments/teacher_transfer_v1/test_split_integrity_v1.py`. The checker requires separate `train`, `selection`, `confirmation`, and `lockbox` JSON receipts; verifies receipt schema, declared role, nonempty membership, lowercase SHA-256 fields, and the selected Lightning-derived Global-mass tokenizer digest (`b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`). It rejects the stale `1888c859…` tokenizer. Across all six role pairs, it checks exact opaque item key, source-byte digest, and normalized-text digest intersections.

Output contains only aggregate counts and receipt digests. It never prints item-level values. Missing/malformed input returns `FAIL_INPUT` (exit 2), any intersection returns `FAIL_OVERLAP` (exit 1), and a zero-intersection result is explicitly `PASS_ENUMERATED_HASH_RULES_ONLY` with `clearance: false` (exit 0). This is a bounded exact-hash proof, not an integrity clearance.

## Evidence and verification

- Baseline checkout revision: `3e3298bd68e818867649f92a2b413e44aba5a7d9`.
- Relevant prior receipt: `docs/research_notes/t64-training/lightning16k_disjointness_receipt_v1.md`. It records the unresolved General-root 178 train / 4 validation locked-evaluation hits and missing final confirmation and lockbox membership receipts. No attempt was made to open lockbox contents.
- Command: `python3 -m unittest -v test_split_integrity_v1.py` from `experiments/teacher_transfer_v1/`.
- Result: 5/5 synthetic tests passed: disjoint roles, exact cross-role overlap, missing role, missing input fail-closed behavior, and stale 1888 tokenizer rejection.
- `git diff --check -- experiments/teacher_transfer_v1/split_integrity_v1.py experiments/teacher_transfer_v1/test_split_integrity_v1.py`: passed.
- No real aggregate receipt run was possible in this bounded task: a complete authorized set of four final role receipts was not present in the supplied task context. The checker was tested only with synthetic fixtures.

## Files and SHA-256

- `experiments/teacher_transfer_v1/split_integrity_v1.py` — `c9463a167b79b9a5d00d3983e1f98edc14da1492786f3a12c92b93e6048faffc`.
- `experiments/teacher_transfer_v1/test_split_integrity_v1.py` — `9944764a2bb66a649a1e3e90cd5bc5560199b7071e108e7edbc7d0a53383e949`.

## Remaining gates / next justified work

Provide owner-authorized, privacy-safe role receipts for the actual candidate split and independently accepted evidence for the legacy 178+4 and exact-hit dispositions. Then run this checker on those receipts and preserve the aggregate report. A successful run still does not authorize training or scoring: the existing leakage/lockbox hold requires independent acceptance and current resource admission. Reproducible tokenizer round-trip / target shard proof remains a separate gap; this implementation does not claim it.
