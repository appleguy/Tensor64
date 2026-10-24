# Task for wrx-lead: screen S1 (--moe-telemetry-log-only), rule pre-registered in ledger 4d1dd672 (section "THROUGHPUT LANE (D)")
Code: Mac main commit 7da00193 (fetch it; reviewed: 32 tests pass, CPU torch.equal parity of loss/grads, telemetry on logging micro-batch identical, route_telemetry not called otherwise).
Runs (one 4090, back to back, same GPU, same stack/snapshot >= 7da00193 for BOTH arms, no preemption of the E_dense/N3B queue; GPU1 after the E_moe rescore):
- Arm B: the H6 E_moe production argv (F:\Tensor64\runs\h6_e_moe\run_meta.json args) with `--steps 700`, new save dir, `--log-every 50`, no persona eval, seed 1996.
- Arm F: identical plus `--moe-telemetry-log-only`.
- Smoke QAT: arm F with `--steps 100 --qat-start-frac 0` (must finish with finite loss).
Report (mail, paths + numbers): median marginal tok/s over steps 300-700 for B and F from progress.jsonl, ratio F/B; mean loss over steps 300-700 for each; peak GB each; logged MoE telemetry fields at log steps (moe_entropy_mean, moe_overflow_mean, router_balance, expert_drop_frac) for both; non-finite counts. I apply the rule (ratio >= 1.10, |dloss| <= 0.0027, peak <= +0.5 GB, telemetry within 5 %). If unprofiled steady-state is easy, also one 3-step torch.profiler capture of arm F (steps 300-302, same harness as prof_h6s) to show the sync count dropped from 1,168.
