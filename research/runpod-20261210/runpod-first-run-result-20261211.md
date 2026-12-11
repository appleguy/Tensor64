# RunPod first training run — fade-in recurrence arm on a community 3080 (2026-12-11)

One command: `python3 tools/run_cloud.py --schedule fade` (see `TOOLSET.md`). This is the first
end-to-end Tensor64 training run on a rented RunPod community pod: pick by tokens/$, create, prove
connectivity, upload, train 400M tokens, pull checkpoints, delete.

## What ran

| | |
| --- | --- |
| Pod | `nl0xsqnqm2oz0m`, community RTX 3080 10 GB, $0.17/h, host 201.238.124.65 |
| Arm | `d512e10` (144.2M params) + `--schedule fade --fade-start 0.2 --fade-end 0.6` |
| Batch / ctx | 16 × accum 4, ctx 512 (same as the flux p400 baseline) |
| Tokens | 400M (12,207 steps), eval/save/ckpt every 100M, QAT from 80 % |
| Throughput | 43.2k tok/s steady; 39.9k tok/s mean over the full run (incl. evals, QAT switch) |
| Wall | 2.78 h (10,014.9 s), start 22:03 PST, last step 01:01 PST |
| Cost | **$0.568** for the training pod (200.6 min at $0.17/h) |

The fade schedule blends the second loop in per group, `x = x_fade0 + α·(x − x_fade0)` in fp32,
with a non-persistent buffer (`loop_fade_alpha`) and a blend flag: the checkpoint ABI is unchanged
and α=0 is bit-identical to one loop. α rises linearly 0→1 over 20 %–60 % of tokens; from 60 %
the model trains at the full two loops (verified in `progress.jsonl`: α 0.6057 at 44 % tokens,
1.0 and `qat: true` at the end). Eval forces α=1, so `val_ce_layout` is the deployed-depth number,
directly comparable to the baseline's `val_ce_layout`.

## Correctness before renting

`trainer/tests/test_fade_in.py` (12 checks, flux CPU, rerun before every start):
α=0 bit-identical to one loop (max_abs_diff 0.000e+00), α=0 gradients identical (worst_rel
0.000e+00), α=1 matches the two-loop forward to 8.6e-07 (float rounding), α=0.5 interpolates,
buffer absent from `state_dict`, the schedule curve is exact, and `fade` keeps every loop from
step 0.

Data: only the token prefixes `MixLoader` reads are shipped (RNG draw simulation, seed 0),
byte-identical to the flux prefixes (7/7 sha256), plus `val-all.bin`. 817 MB raw → 336 MB
zstd-12 → 347 MB tar; uploaded in 41 s at 8.4 MB/s (6 parallel streams).

## Results (val CE, lower is better)

| tokens | baseline 2-loop (flux) | fade (pod) | Δ fade − base | pod tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 100M | 2.5105 | 2.5416 | **+0.0311** | 43183 |
| 200M | 2.2234 | 2.2057 | **−0.0177** | 43094 |
| 300M | 2.0891 | 2.0737 | **−0.0155** | 43047 |
| 400M | — (baseline OOM) | **1.9448** | — | 40058 |
| final (524k-token val) | — | 2.1473 | — | 39940 (mean) |

Reading: the fade arm starts 0.031 worse at 100M (as expected: the first fifth of tokens trains at
one loop and is evaluated at two), crosses the baseline between 100M and 200M, and is 0.016–0.018
better at 200M and 300M. At 400M it reaches 1.9448 with no baseline counterpart.

Baseline caveat: the flux `p400-d512e10` run OOM'd at 319.5M tokens when QAT enabled (8 GB 3070),
so it has no 400M point. It stopped with `rc=1` at 22:13 on 12-10; its eval files at 100/200/300M
are intact in `/mnt/d/t64/c2k-v2/p400-d512e10/`. The pod's `metrics.json` "final" eval uses
524,288 val tokens (2.1473), so it is not comparable to the 262,144-token eval points above.

## Failed pods and their cost

| pod | card | failure | action | cost |
| --- | --- | --- | --- | ---: |
| `ld2kkuuhcq4ftp` | 4090, 194.14.47.19 | `cuInit` 999 (CUDA unknown error) | deleted in 6 s, host keyed | $0.001 |
| probe | 3080, 64.119.209.250 | no direct 22/tcp in 120 s | deleted at deadline | $0.006 |
| probe | 5080 | passed probe, deleted by `--probe-only` | — | $0.001 |
| `nl0xsqnqm2oz0m` (first start) | 3080 | image has torch 2.9.1 but no numpy; unit test exit 3 | numpy preflight added, restarted on same pod | included above |

Two own-code bugs were caught and fixed on the first pod rather than re-rented: the missing numpy
(PEP 668 → `--break-system-packages`) and `fade` falling through to the 1-loop dense-ramp path.
A third, the scp option list (`-p` before `-P`), broke the driver's checkpoint pulls; a sidecar
puller (`tools/pull_ckpts.py`) ran the artifact path instead, and all four checkpoints are local.
The driver declared "stalled" at 01:03 because the final 13-minute 524k-token eval exceeded its
10-minute no-progress window; training had already written `metrics.json` at 01:02. The window is
now 20 minutes.

Total spend for the whole task: **~$0.58** (training pod $0.568 + $0.008 failed probes). No credit
bought, no network volume, one pod at a time; `GET /pods` after the run: none.

Temporal: the first work item (`lane/opencode/tensor64.runpod.owner`) closed as
`unknown_settlement` (lease lost before the result was signalled), so the authoritative verdict is
recorded on `lane/opencode/tensor64.runpod.owner.closeout2`: `completed`, detail = this report's
path and the result above.

## Reproduce

```sh
cd /Volumes/sNVM/workspaces/Tensor64/research/runpod-20261210
python3 tools/runpod.py gpus                       # live tokens/$ ranking
python3 tools/run_cloud.py --schedule fade --tag fade400m --max-hours 3.5 --attempts 8
python3 tools/compare.py --run runs/fade400m-d512e10-fade
```

## Artifacts

- `runs/fade400m-d512e10-fade/` — `eval-step3052/6104/9156/12207.json`, `ckpt-99M/199M/299M/399M.pt`,
  `engram-*.pt`, `metrics.json` (final), `train.log`, `progress.jsonl` (full α trace), `pod_info.txt`.
- `pod-ledger.jsonl`, `state/bad_hosts.json`, `state/pod_identity.jsonl`, `state/pull_ckpts.out`.
- Canonical skill: `mac.local:/Volumes/NVM/Guidance/skills/tensor64/runpod-community-pods/SKILL.md`
  (v2, backup `.before-20261211-v2`), repo copy `repo/.agents/skills/runpod-community-pods/SKILL.md`
  and `repo/tools/runpod/`; SkillRet rebuild returns the v2 description on a
  "rent a RunPod GPU for training" query.
