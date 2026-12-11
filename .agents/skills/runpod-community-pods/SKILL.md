---
name: runpod-community-pods
description: "Use before renting, debugging or budgeting a RunPod Community (or Secure) GPU pod for Tensor64 training: pick by tokens/$, the one-command picker/probe/upload/run toolset, REST v2 endpoints, the image's missing numpy, the 120 s SSH deadline, the fail-fast host probe, zstd data slicing, and the spend/delete rules. Complements the runpod:* plugin skills with what we measured."
---
# RunPod pods for Tensor64 training (v2, 2026-12-11)

Tools (one command, tested end to end): `/Volumes/sNVM/workspaces/Tensor64/research/runpod-20261210/tools/`
`run_cloud.py` picks, creates, probes, uploads, starts, pulls checkpoints and deletes; `runpod.py` is the
API/picker CLI (`gpus`, `pods`, `pick`, `create`, `delete`); `make_bundle.py` slices and compresses the data;
`push_code.py` updates code on a live pod; `pod/run_pod.sh` is the on-pod entry with the self-timeout.
History and the 79-pod failure tables: bottom of this file and
`docs/research_notes/2026-10-23_runpod_community_pod_issues_v1.md` (in the Tensor64 repo).

## Newest practice: rent, prove, upload, train, delete
1. **Pick by tokens/$ for the real workload**, never by card name: `tok/s * 3600 / $/h`. For the 144M
   fade-in arm (batch 16x4, ctx 512, bf16, `--compile default`): 3080 **43.9k tok/s measured** ($0.17/h,
   400M ≈ 2.5 h ≈ $0.43), 3070 28.3k on flux (reference), 5080 105 TFLOPS bf16 in the probe ($0.39),
   4090 is the best tokens/$ when in stock ($0.34). `python3 tools/runpod.py gpus` ranks the live catalog.
   Run `pick` twice: availability is transient (a card can read LOW and then vanish from the filtered list
   two minutes later). Prefer re-trying the same card on a new host over dropping to a slower one.
2. **REST v2 only**: `https://api.runpod.io/v2` with `Authorization: Bearer <key>`; `rest.runpod.io` does
   not resolve from the Studio. `GET /catalog/gpus?include=AVAILABILITY&product=POD&cloud=COMMUNITY` gives
   per-GPU price/stock/`cudaVersions`; `POST /pods` with `gpu.allowedCudaVersions` (the *host* CUDA list —
   a cu128 image runs on a 13.0 driver fine); `GET /pods/{id}` exposes `ssh.direct` only once the mapping
   exists; `DELETE /pods/{id}` then poll `GET /pods` until the id is absent. GraphQL (`api.runpod.io/graphql`)
   works but has introspection disabled and `myself{balance}` is not a field (use `clientBalance`).
   Read the key in-process; never argv, never on a pod.
3. **The pytorch image ships torch 2.9.1+cu128 but no numpy**, and pip is PEP 668: preflight
   `python3 -c "import numpy" || pip install --no-cache-dir -q --break-system-packages numpy` (5 s).
   No venv and no torch reinstall are needed for this trainer (triton 3.5.1 is in the image).
4. **Upload only the token prefixes the loader reads**: per-source `draws * 8192 * 2` bytes plus 8706
   tokens of slack (a wrap would change data order), computed by simulating `default_rng(0)` over the mix
   weights. 817 MB instead of 25 GB. `zstd -12` gets it to 336 MB (41 %; the 5 zero high bits of the uint16
   tokens do the work — 11-bit packing is not worth the decoder). Ship it as one tar with the code, split
   into 8 MB chunks, push with 6 parallel `ssh ... dd of=chunk` streams: **347 MB in 41 s (8.4 MB/s)**,
   then verify sha256 on the pod before extracting.
5. **Probe in 10 s, delete on the first failure** (`tools/run_cloud.py` does it): hostname, egress IP,
   machine-id, `nvidia-smi` (driver, clocks, compute mode, ECC), torch+numpy import, a 4096² bf16 matmul
   with TFLOPS, disk free. A card that fails `cuInit` is not debugged: delete (~$0.001) and key the host.
6. **120 s to a real TCP 22 mapping**, then delete; 41 % of the historic pods never got one and 600 s waits
   never rescued a stall. `startSsh: true` + `ports: ["22/tcp"]` + `PUBLIC_KEY` in `env` at create.
7. **Checkpoint off the pod** every 100M tokens (`--save-every-tokens 100000000 --ckpt-every-tokens 100000000`
   writes `ckpt-<tag>.pt` + `engram-<tag>.pt`); the driver pulls them while training continues.
8. **Two independent stop paths**: the driver deletes in `finally` (and the ledger + `GET /pods` check proves
   it), and a pod-side watchdog `sleep <budget>; pkill -f '[t]rain_c2k'; sleep 60; kill 1` ends the container
   if the driver is lost. Never `stop` a pod; always delete. One pod at a time.
9. **Money, measured**: 400M tokens on a community 3080 ≈ $0.43. Failed pods cost $0.001 (probe/CUDA) to
   $0.006 (120 s no-SSH). Budget attempts and wall-clock, not dollars; expected run cost is a few dollars.
10. **pkill self-match**: `pkill -f train_c2k_canonical` run over ssh also kills the ssh command carrying
    that string (its own cmdline). Use the `[t]rain` bracket form in any remote restart.

## Host and failure registry
`state/bad_hosts.json` is keyed by egress IP **and** `<ip>|<gpu>`: check it before setup, write to it on
every probe failure. `state/pod_identity.jsonl` keeps one record per pod that reached SSH (host, IP,
machine-id, driver, TFLOPS, disk). Pre-create filtering exists only by GPU/cuda/memory/vCPU fingerprint, so
each new site costs one create before it can be ruled out.
Known-bad today: `194.14.47.19` (4090, cuInit 999), `38.65.239.56`, `64.119.209.250` (3090/5090 profiles),
`216.249.100.66`, `99.69.17.69`.

## Rules that still hold
- `gpu.allowedCudaVersions` is an exact match on the host list, so pass the whole available list
  (`["12.8","13.0"]`); a 400 means "try the next card/DC", 429 back off, 5xx retry.
- Size the container disk at create (40 GB is enough for the 1 GB bundle; editing later resets the pod).
- Log host identity for every pod, including the ones deleted before sshd answers (fingerprint only).
- Numerics follow the host stack, not the card: do not gate a cross-host bit-match on a pod (a no-fla
  retry was bit-identical on the same pod; different hosts differ at the ~1e-3 near-tie level).
- A host can pass everything and still be slow on the network: measure `/proc/net/dev` or a 100 MB pull
  before a long install. Skills grant no spend permission: quote the $/h and the cap before every create.

## Consolidated history (79 pods, 10-20 → 10-24; details in the research note)
| failure | share of 74 deletes | what fixed it |
| --- | ---: | --- |
| no direct 22/tcp (image-pull stall) | 41 % | delete at 120-150 s; 600 s never helped |
| known-bad host re-hit | 38 % | fingerprint + egress-IP registry, delete in ~4 s, card cooldown 20 min |
| CUDA init fault | 5 % | key the host, skip |
| phase A / setup fault | 5 % | disk floor, isolated venv, fail-fast import |
| numerics gate (top-1 ~0.990 vs 0.999) | 4 % | no fix — cross-host; closed the 9B cache route |

Secure Cloud smoke (10-24, $0.3164 of $6): RTX PRO 6000 MIG 24 GB $0.69/h and A6000 $0.59/h both matched
the WRX 4090 reference to 0.0008 and ran 119-185k tok/s; ~7 own-command mistakes, each fixed from logs.
First end-to-end training run on a community pod: 2026-12-11 (3080, $0.17/h, fade-in arm) — see
`research/runpod-20261210/runpod-first-run-result-20261211.md`.
