# Task: read-only second read of the kernel-optimization diff (no running code, no GPU, no web)

Goal: find places where an OPT-IN flag could change numerics or the default path, so the owner can trust "defaults unchanged" and know which flags need CUDA parity tests.

Inputs (read only):
- Worktree: /Volumes/NVM/AI_Agent_Runtime/worktrees/Tensor64-t64-codesign-kernel-opt-20261023 (branch agent/t64-codesign-kernel-opt, base = main at lease time). Run `git diff main...HEAD` there for the diff; do not edit, commit or run python.
- Files: experiments/t64_quality/kernel_optimizations.py (765 lines), triton_kernels_v1.py (655), train_t64cs.py (+88 lines of flags), and the reference code they patch: experiments/t64_quality/t64cs_hybrid.py (MoE experts ~line 244-303, forward ~538-675, Engram ~311+).
- Author's claims: docs/research_notes/kernel_opt_20261023/RESULTS.md (gains are ANALYTIC, not measured).

For each flag in train_t64cs.py (--opt-flags, --defer-telemetry, --sdpa-backend, --sdpa-enable-gqa, --fused-ce, --moe-fast, --qat-fast, --qat-loop-cache, --engram-fast, --engram-sparse-adam, --pack-projections, --adamw-capturable) answer:
1. Does the patched code reproduce the original semantics exactly (same math, same dtype/rounding order, same RNG use, same dropped-token rule for MoE capacity, same QAT tile grouping 8x64, same gradient flow)? Quote file:line for any difference.
2. Does the flag touch anything when it is OFF (monkeypatch applied at import, changed code order, changed optimizer construction)? Quote file:line.
3. What test would catch a mismatch that the existing CPU tests (test_kernel_optimizations.py, test_triton_kernels_v1.py) cannot (CUDA-only, bf16, MoE with drops, resume from checkpoint)?
Rank findings: BLOCKER (changes results or default path), RISK, NIT. Say "not verified" instead of guessing; do not invent line numbers.

Output: /Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/flash_kernel_audit/REPORT.md, one table row per flag plus a ranked findings list, under ~120 lines.
Finish line: every flag has an answer to 1-3 with file:line evidence or "not verified"; report written; nothing else modified.
Authorization: this task file authorizes reading the paths above and writing only REPORT.md; no peer messages needed.
