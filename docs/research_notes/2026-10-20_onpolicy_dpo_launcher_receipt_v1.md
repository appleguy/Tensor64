# On-policy DPO launcher receipt (2026-10-20, Sonnet worker for T64 Lead)

Status: READY, NOT LAUNCHED (waiting for the Lead's confirmation of the WRX80 Lead's 3090 GO).
Commit: `09878ab` (miner flag + tests + launcher). Rule/hyperparameters unchanged from the ledger pre-registration.

- Miner: `dpo_onpolicy_mine_v1.py --degenerate-rejected` (opt-in, default OFF identical; pair rows get `pair_type`
  (`single_violation`/`degenerate`) and `rejected_degenerate_reasons` only when ON; stats.json gets a `degenerate_rejected`
  block: pair-type counts, per-type yield per prompt, degenerate-sample rate, cap-without-EOS rate). Degenerate rejected is used
  only for prompts with a verifier pass and no single-violation fail; chosen must be clean-EOS, policy-clean; length within 15%.
- Tests: `nice -n 10 /opt/anaconda3/bin/python3 -m pytest -q experiments/t64_quality/test_dpo_path_v1.py` -> 14 passed (6 new).
- Launcher: `experiments/t64_quality/direct_runs/L97n_onpolicy_dpo_direct_launcher.py`; HERE `T:\z-scratch\t64q1\direct\L97n_onpolicy_dpo`;
  GPU 2 only; mine batch size 256; arm run dir `runs\direct_ONP_L97n_from_DPOs50`; evals `evals\direct_ONP_L97n_from_DPOs50_*`;
  val_rescore (non-gating) vs DPO s50 written to `fixed_val1996_n1024_ONP_vs_DPOs50.json`.
- Dry-run output: `T:\z-scratch\t64q1\direct\L97n_onpolicy_dpo\dryrun.txt` (21 lines, rc 0).
- Launch command (after GO): `start "" /belownormal cmd /c T:\z-scratch\t64q1\direct\L97n_onpolicy_dpo\run_launcher.cmd`
  (same pattern as the L256 launcher; stdout to `launcher.stdout`).

## Extra WRX80 inputs staged (not in repo; the miner defaults point at Mac paths)
Under `T:\z-scratch\t64q1\direct\L97n_onpolicy_dpo\inputs\` (copied from `/Volumes/NVM/Tensor64-Private/working/if-constraints-v1`):
`ifc1\request.jsonl` (sha256 9b9e6eea..), `ifc2\request.jsonl` (b7d93105..), `build_stats.json`, `ifc2\source.json`;
`lingua_venv\` (new venv, `pip install lingua-language-detector`) for the miner's long-response language check.
The IFEval 541 input is fetched by URL (WRX80 has network; the miner checks its pinned sha256).

## Files copied to `T:\z-scratch\t64q1\repo` (scp only; sha256 verified on WRX80)
- experiments/t64_quality/dpo_onpolicy_mine_v1.py  2fffff98122c278924eb870bba3c238784378d11b508856672cdea639cb3e8ea
- experiments/t64_quality/test_dpo_path_v1.py  e543f695094856ee4b5a1bb329c7adea23820e8f69ac90188ae93213cdcd08b0
- experiments/t64_quality/direct_runs/L97n_onpolicy_dpo_direct_launcher.py  48a4651c6c0506c749d9972a08c4508d78de1bd893aaee2a66c0a32625ae0b57
(`run_launcher.cmd` was written into HERE, outside the repo.)

Untested: the full miner has not been run on the 3090 (no GO); mining batch size 256 is unverified for memory.
