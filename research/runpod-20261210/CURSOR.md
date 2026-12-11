# CURSOR — RunPod owner (ds4)

Updated: 2026-12-10 22:35 PST

## State
- **Run 1 training**: community RTX 3080, pod `nl0xsqnqm2oz0m`, host 201.238.124.65:11035,
  $0.17/h. Restarted 22:03 PST with the fade fix (`loops: 2` confirmed, `fade_alpha: 0.0`
  logged). ~43.5k tok/s, 400M tokens ETA ~00:30 PST. Driver pid 19813
  (`runs/driver-fade400m.out`); puller pid 58868 (`state/pull_ckpts.out`) pulls
  evals/ckpts/logs every 60 s (the running driver predates the scp fix, so the puller
  is the artifact path).
- Fixes landed: `loops_for_training` keeps every loop for `fade` (was 1 loop); numpy
  preflight `--break-system-packages` in `pod/run_pod.sh`; scp option bug in
  `run_cloud.py`/`push_code.py`.
- Failed pods: 4090 host 194.14.47.19 cuInit 999 ($0.001); 3080 host 64.119.209.250
  no 22/tcp 120 s ($0.006). Both keyed in `state/bad_hosts.json`.
- Baseline: flux p400-d512e10 OOM'd at 319.5M tokens (QAT enable); evals exist at
  100M/200M/300M only (2.5105 / 2.2234 / 2.0891).
- Toolset published: `TOOLSET.md`, `repo/tools/runpod/` (commit 8c4729bcb).
- Skill v2 published to mac canonical (sha `de2d2948…`, backup `SKILL.md.before-20261211-v2`),
  repo copy committed (0da2bd75d), SkillRet rebuilt; search "rent a RunPod GPU for
  training" returns the v2 description (revision `c72255aa…`).

## Next
- At 100M eval: compare `val_ce_2loop` vs baseline 2.5105; relay tensor64-lead.
- Watch QAT enable at 320M (the flux baseline OOM'd there; 3080 has 10 GB, peak 4.9 GB
  reserved pre-QAT).
- Write `runpod-first-run-result-20261211.md`, final ledger + `GET /pods` empty check.
- Temporal closeout for `lane/opencode/tensor64.runpod.owner` with evidence paths.

## Blockers
- none
