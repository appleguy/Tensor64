# Corpus Acquisition Policy

## Rules
1. Pin source repositories to exact commits/tags.
2. Record the original and canonical URL.
3. Hash downloaded bytes with SHA-256.
4. Never substitute a Git object SHA for SHA-256.
5. Deduplicate identical bytes by SHA-256 while retaining all source aliases.
6. Record licensing/redistribution status conservatively.
7. Prefer source text/PDF text extraction over OCR; use OCR only when required.
8. Do not bulk-mirror huge unrelated repositories; preserve exact relevant files or central repos.
9. Keep historical release binaries distinct from current source head.
10. Label evidence type: primary documentation, primary source code, physical measurement, emulator behavior, community claim, or inference.

## Desired tooling
- reproducible fetch script for open-source repositories/releases
- manifest verifier
- SHA-256 deduplicator
- web snapshot metadata helper
- PDF text extraction where legally appropriate
