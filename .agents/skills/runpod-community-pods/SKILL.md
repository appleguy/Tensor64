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

## Open questions (see the research note)
Whether Secure Cloud 4090 (~$0.69/h, TCP-enabled by default) beats Community on cost per delivered result; whether `ssh.direct` ever appears after the 150 s deadline; any pre-create signal of a host's public-IP support.
