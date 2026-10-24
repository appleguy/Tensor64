---
name: runpod-community-pods
description: Use before renting, debugging or budgeting a RunPod Community (or Secure) GPU pod for Tensor64 work: connectivity (no 22/tcp), 400 capacity errors, CUDA init failures, disk floors, host identity, and the spend rules. Complements the official runpod:* plugin skills with what we measured.
---
# RunPod pods for Tensor64 (lessons, v1 2026-10-23)

Read first: `docs/research_notes/2026-10-23_runpod_community_pod_issues_v1.md` (failure table with sources) and the owner's recorded selector texts in `docs/research_notes/ULTRA_DECISION_LEDGER.md` (latest: entry 95366060 plus the 19:2x widening). Skills grant no spend permission: re-read the authorizing owner text verbatim and quote the hourly price before every create; never touch the owner's account, funds or keys.

## Rules that save money and time
1. Request a CUDA floor, not an exact set: `gpu.minCudaVersion: "12.8"` (our image is cu128). `allowedCudaVersions` is an exact match and turns LOW stock into a 400 "no longer any instances". A 400 means "try the next GPU/DC", not an outage; 429 back off by Retry-After; 5xx retry.
2. Create with `startSsh: true`, `ports: ["22/tcp"]`, an official runpod image (they start sshd from `PUBLIC_KEY`). `ssh.direct` is null until the container runs and the mapping exists; proxy SSH (`ssh.runpod.io`) is a shell only (no scp/sftp). Many Community hosts have no public IP, so expect a share of pods with no direct 22/tcp: delete them at the deadline (about $0.01-0.03 each) and log the host.
3. Log host identity for EVERY pod, including failures: put `hostname; curl -s ifconfig.me; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,clocks.max.sm --format=csv` in the start command and read it with the MCP `stream-pod-logs` (works without SSH). Then bad_hosts.json can be keyed by egress IP for no-22 as well as CUDA faults.
4. First on-pod step: `nvidia-smi -q` (ECC, retired pages) and a 10-second CUDA matmul. A faulty card is not debugged: delete and redeploy elsewhere.
5. Size container disk at create time (editing resets the pod): `disk >= 2 x (weights + venv) + 40 GiB free floor`; 100 GB worked for the 9B cache. Container disk is wiped on stop; always delete pods in `finally`, never stop them.
6. Pods are disposable: IP, port and pod id change on migrate/restart; there is no spot and no max-lifetime field in REST v2. Checkpoint results per block and verify hashes on the Mac.
7. Record per pod: GPU, price, cudaVersion, driver, egress IP, time to RUNNING, time to mapping, outcome, cost. Compare tok/s against the WRX 4090 reference before scheduling a long block on a host.

## Measured yield (36 pods to 10-23 21:3x; details in the research note)
No direct 22/tcp 56 %; 3090 8/8, PRO 5000 Blackwell 6/6 (host class, not GPU). 10 of 13 4090 attempts hit ONE bad machine until keyed in bad_hosts: key bad hosts by SSH host and egress IP and skip them before setup. Only 4 hosts gave SSH. Pod cost is negligible ($0.78 total); budget attempts and wall-clock, not dollars.

## Driver outcome tally (community_watcher.log, 50 q9b-driver results to 10-23 23:3x)
no direct 22/tcp (image-pull stall) 22 (44 %); known-bad host re-hit and deleted at once 17 (34 %, about $0.002 each); create refused 422 (driver schema bug, fixed) 5; CUDA init failed 4; phase A failed on sentinel/chunk 0 (disk floor, then GPU passthrough) 2; pods that ever accepted a chunk 0: 0. Total spend $0.97 of $40 after 55 pods: attempts and wall-clock are the cost, not dollars. A bad site is only recognised after create (egress IP appears after SSH), so each re-hit costs one create; the fingerprint registry (gpu|cuda|mem|vcpu) is the only pre-SSH signal and it works only for stalls, not for CUDA faults.

## Failure types measured 10-23 evening (details: research note, "Measured outcomes v3")
- **Image-pull stall** (what "no direct 22/tcp" mostly is): `stream-pod-logs` shows "create container: still fetching image" every 16 s, no container ever starts; 600 s waits did not rescue it (3090 x3 profiles, A100 40 GB). Fix: delete at the wait deadline; do not wait longer. Two hosts reached SSH in under 20 s, so it is host-specific (image not cached or slow link). Whether the classic `runpod/pytorch:2.4.0-py3.11-cuda12.4.1` tag pulls faster is being A/B tested (driver alternates images; compare `image` in launch_log.jsonl).
- **GPU passthrough fault**: SSH and `nvidia-smi` work but `cuInit` returns 999 (CUDA unknown error) before torch is involved; device nodes show a non-zero minor (`/dev/nvidia2`, `/dev/nvidia3`). Seen at three sites (4090 38.65.239.56; 3090 and 5090 behind 64.119.209.250; 5000 Ada 216.249.100.66). Not fixable from the container: delete and skip. Key bad hosts by egress IP + host profile; two failed profiles behind one IP make the IP a bad site.
- **Software mismatch after the torch pin (not a host fault)**: first pod to pass identity + matmul + setup (3090, 99.69.17.69, 10-23 23:49, classic 2.4.0 image) failed phase A at 00:06 with `ModuleNotFoundError: Could not import module 'Qwen3_5ForCausalLM'`, root cause `operator torchvision::nms does not exist`: the image's torchvision 0.19.1 / torchaudio 2.4.1 (built for torch 2.4.1) stay visible through `--system-site-packages` after `torch==2.11.0+cu128` is installed. Fix: install `torchvision==0.26.0` (cu128 index, `--no-deps`) in setup (commit with this entry; untested on a pod until the next one passes setup). Read `phaseA.log` from the top, the real error is above the final exception.
- **get-pod has no machine id**: use fingerprint `gpu|cudaVersion|memory|vCPU` right after create; delete at once when a fingerprint has 2+ stalls and 0 successes.
- **Do not kill the driver while a pod exists**: SIGTERM is now converted so `finally:` deletes the pod, but still check `list-pods` after any restart. RunPod REST returned 502 for several minutes on 10-23 22:10 (API-side): retry later, never create blind.

## Open questions (see the research note)
Whether Secure Cloud 4090 (~$0.69/h, TCP-enabled by default) beats Community on cost per delivered result; whether `ssh.direct` ever appears after the 150 s deadline; any pre-create signal of a host's public-IP support.
