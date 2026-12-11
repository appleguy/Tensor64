# RunPod toolset (one command)

Published copy of the Tensor64 RunPod toolset. The running tree with the data
bundle and state is `/Volumes/sNVM/workspaces/Tensor64/research/runpod-20261210`;
point `T64_RUNPOD_ROOT` at it (or at any directory holding `state/`, `bundle/`,
`runs/` and `pod-ledger.jsonl`).

## One command

```sh
T64_RUNPOD_ROOT=/Volumes/sNVM/workspaces/Tensor64/research/runpod-20261210 \
  python3 run_cloud.py --schedule fade --tag fade400m --max-hours 3.5 --attempts 8
```

It picks the best tokens/$ community GPU in stock, creates one pod, waits 120 s
for a real TCP 22 mapping, runs the fail-fast probe, uploads the 347 MB bundle,
starts the 400M-token fade-in run, pulls evals and checkpoints while training,
and deletes the pod in a `finally` (ledger + `GET /pods` absence check).
Use `--probe-only` for a 2-minute connectivity test, `--status` for live progress,
`--gpu "NVIDIA GeForce RTX 4090"` to put one card first.

## Files

| file | use |
| --- | --- |
| `run_cloud.py` | the one command above: pick → create → probe → upload → run → pull → delete |
| `runpod.py` | REST v2 CLI: `gpus` (tokens/$ ranking), `pods`, `pick`, `create`, `delete`; ledger and bad-host registry |
| `make_bundle.py` | slices only the token prefixes the loader reads, zstd-12, manifest + tar (`--slice` pulls from flux) |
| `push_code.py` | push the current trainer tree to a live pod; `--restart` also restarts the trainer |
| `pull_ckpts.py` | pull evals/checkpoints/logs as they appear (safe beside the driver) |
| `compare.py` | val CE table: flux baseline vs a pod run |
| `../pod/run_pod.sh` | on-pod entry: pod info, numpy preflight, unit test, trainer, watchdog |

## Invariants

- Key read in-process from `/Volumes/sNVM/Credentials/runpod-api-key.txt`; never argv, never on a pod.
- One pod at a time, delete never stop, pod-side watchdog as the second stop path.
- 120 s SSH deadline; delete on the first probe failure and key the host in `state/bad_hosts.json`.
- Only token prefixes + val + code leave the hosts (817 MB raw → 336 MB zstd).
