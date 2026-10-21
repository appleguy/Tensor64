# Task: finish L7b (T64 Lead, 2026-10-20 ~19:00 PDT)

Continue `2026-10-20_task_moe_l7b_paired_200m_v1.md` (same rules, GPU 1 only, same stop list, same adopt rule); the partial receipt `2026-10-20_moe_l7b_paired_200m_receipt_v1.md` (5d0f0d5) lists what exists under `T:\z-scratch\t64q1\moe_l7b_20261020\`. The stop cause (T: free 23.99 GiB < 25) is fixed: T: free is now ~76 GiB (I deleted old speed-probe `latest.pt` files).

Do, in order:
1. Re-run the interrupted `legacy_s1997` fixed-val rescore (`val_rescore_v1.py`, val seed 1996, 1,024 seqs) with the same scratch sidecar fix as before.
2. Run `static_s1997` with the exact argv of `logs/legacy_s1997.command.json` except `--moe-dispatch static` (same torch 2.14.1 venv, `--compile model`, no `--device-telemetry`, same trainer snapshot e400edf), GPU gate first, then its fixed-val rescore.
3. Update the receipt in place: complete four-arm table, the four adopt-rule conditions evaluated, the legacy-1996 vs legacy-1997 spread (113,499 vs 135,230 tok/s, same code) stated as the host-load noise floor next to the speed ratio. No verdict; I record it.
4. Write `T:\z-scratch\t64q1\moe_l7b_release_t64lead.txt` when GPU 1 is released. Commit only the receipt with explicit paths, send the receipt as a herdr prompt to `t64-lead` (authorized). Abort and report if T: free < 25 GiB again.
