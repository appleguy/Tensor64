# Task: review the trainopt branch diff (read-only, CPU only)

Ask: review `git diff b05d5c45..644ef5c6` in worktree `/Volumes/NVM/AI_Agent_Runtime/worktrees/Tensor64-zagent-trainopt-20261023` (branch agent/zagent-trainopt, 3,073 lines). Report only defects you can point to by file:line, ranked by harm to a scientific MoE/Engram-vs-dense pair. No edits, no GPU, no SSH, no network.

Check, in order:
1. With ALL new flags off, is the model install, forward, loss, optimizer and checkpoint keys identical to base b05d5c45? (rollback promise in opt_ab/RUNBOOK.md)
2. `defer_telemetry`: bit-identical training math? Anything it skips that is read later (last_stats, logs, tripwires)?
3. `fused_ce_chunked`, `pinned_prefetch`: numeric or lifetime/overlap hazards (buffer reused before the async copy ends, tail chunk, ignore_index -100).
4. `moe_fast_compact`, `engram_vector_hash`: do they change routing, capacity-drop or hash outputs vs the unflagged path (top_k=1, per_layer tied routing, capacity_factor 2.0)?
5. `opt_ab/run_ab.py` and `verify_numerics.py`: do the receipts really enforce all 100 steps, 1e-3 relative, finite checks? Any way PASS is written on a smoke?
6. Run `python3 -m pytest experiments/t64_quality/test_trainopt_slate.py experiments/t64_quality/opt_ab/test_run_ab.py -q` (CPU) and report the result verbatim.

Output: a short list "defect | file:line | why | how to reproduce on CPU", then one line per flag: SAFE-FOR-PAIR / NEEDS-GPU-GATE / REJECT. Write it to `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/trainopt_review/REVIEW.md` (create the dir plus a README.md saying what it is) and send the path to t64-training with `printf '%s' "..." | python3 /Volumes/NVM/AI_Coding_Projects/zagent/ops/fleet/zagent_peer.py t64-training --stdin --from <you>`. That receipt to t64-training is authorized.
