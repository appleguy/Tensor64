# CURSOR — RunPod owner (ds4)

Updated: 2026-12-11 01:20 PST

## State — DONE
- **Run complete**: community RTX 3080, pod `nl0xsqnqm2oz0m`, host 201.238.124.65, $0.17/h.
  Arm `d512e10` + `--schedule fade 0.2–0.6`, batch 16x4 ctx 512, 400M tokens (12,207 steps),
  QAT from 80 %. 2.78 h wall, 39.9k tok/s mean (43.2k steady), **$0.568**.
- Artifacts local in `runs/fade400m-d512e10-fade/`: evals 100/200/300/400M, `ckpt-99M…399M.pt`,
  `engram-*.pt`, `metrics.json`, `progress.jsonl` (α trace), `train.log`.
- Results (val CE, deployed depth): 100M 2.5416 vs base 2.5105 (+0.031); 200M 2.2057 vs 2.2234
  (−0.018); 300M 2.0737 vs 2.0891 (−0.016); 400M 1.9448 (baseline OOM'd at 319.5M, no 400M point).
- Pod deleted at 01:03:01 (driver), ledger `hours 200.6 usd 0.568`, final API check 0 pods.
- Driver said "stalled" at 01:03 because the 13-min final 524k-token eval exceeded the old 10-min
  window; training had already written metrics at 01:02. Window raised to 20 min
  (commit 26e8dbfe0).
- Report `runpod-first-run-result-20261211.md`; toolset `TOOLSET.md` + `repo/tools/runpod/`;
  skill v2 live on mac canonical + repo, SkillRet returns it.
- Temporal: original work `lane/opencode/tensor64.runpod.owner` closed unknown_settlement (lease
  lost before completion); authoritative closeout recorded on
  `lane/opencode/tensor64.runpod.owner.closeout2` — verdict `completed` with the evidence path.
- Relay: tensor64-lead has the training-start notice and the final result.

## Next (optional)
- None required. If a 400M baseline point is wanted, rerun the flux arm with the QAT memory fix.

## Blockers
- none
