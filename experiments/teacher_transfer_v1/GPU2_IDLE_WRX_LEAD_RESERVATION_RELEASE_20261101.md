# GPU2 stale administrative reservation: owner-directed release

**2026-11-01 (10:49 a.m. PST).** WRX80 physical GPU2 RTX 3090, UUID `GPU-67dee5f9-d668-a5de-60c4-44fc348051f3`. Owner asked whether the `wrx-lead` lease was old and unused and to fix it if so. **Released the inactive standing reservation**, not a model process or service, after checking historical ownership and current capacity.

## Discovery: not an orphaned process, but an undated standing reservation

Canonical lease file: `\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv`.

Previous row:
`2<TAB>wrx-lead<TAB>3090 / GLM, not covered by the t64-training grant<TAB><TAB>`

Its holder had **no acquisition timestamp, run ID or expiry**. Historical DeepSeek owner-controlled GPU2 test `F:\z-tmp\glm-engine-comparison-20261030\gpu4090-vs-three-deepseek-20261031\long-context-matched\owner3090-lease-transfer-v2.receipt.json` proves a previous temporary lease was correctly handed back to `wrx-lead` on October 31 at 22:42:26 PDT. Thus this was **deliberately preserved administrative ownership**, not an accidentally forgotten active CUDA job.

At release: NVML GPU2 memory 0 MiB, utilization 0%, no matching native CUDA compute process, no GLM port 19201 listener, no Tensor64 pending/running queue entries. The old `WRX-GLMEngine` scheduled task was `Ready`, *not running*, and its exported XML had zero actual trigger elements and no next-run time; its last recorded run was October 27. We did **not** disable or change this task or its future manual service workflow. GPU0 is occupied by owner-authorized DeepSeek Maya-S; GPU1 is dedicated to Tensor64 after separate Qwen retirement, and both were protected.

## Mutation and independent verification

One-time script: `experiments/teacher_transfer_v1/wrx_gpu2_idle_standing_lease_retirement_20261101.py` (SHA256 `e57a87c171c1e05f1bf371f576467f7bd2ac2eb9ad6effd67120417e40d43b4b`). On WRX `F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\gpu2-lease-retirement-20261101\`.

- Checks exact physical GPU2 UUID, NVML zero memory/util, no compute process, task/port/queue absence, and original full row identity.
- Uses Windows `CreateFileW` with `FileShare.None` and strict compare-and-swap against the unique original undated `wrx-lead` GPU2 row. It preserves all other row bytes and restores neither service nor workload.
- Saves full original canonical lease bytes to private `CANONICAL_LEASE_BEFORE.tsv`, verifies their hash, writes **only GPU2** as `free` with timestamp and explicit retirement provenance, flushes, and reads the complete file back.
- Creates a unique, immutable `GPU2_RELEASE_RECEIPT.json` and refuses to repeat the operation.

Verified result, read back again at 10:50 a.m. PST:

| Field | Before | After |
|---|---|---|
| GPU2 holder | `wrx-lead` | **`free`** |
| Timestamp | Blank | `2026-11-01T18:49:39.389408+00:00` |
| GPU2 VRAM | 0 MiB | 0 MiB |
| GPU2 CUDA processes | 0 | 0 |
| GPU0 and GPU1 lease rows | Preserved | Exact original bytes |

Canonical full-file SHA **before**: `b18b94c09dae1e895013266e37ad6556d23bd80f207727407eaa7b447b53e920`.

Canonical full-file SHA **after**: `684114b86aa1fae8ca00be442492df231fccd998b2911fef2e7d60c82ed2185d`.

Immutable private receipt SHA256: `dcda855e9a9df44d3b2177360936d66a8c0178ce8bd15e1225c73409b6564751`. Post-change independent readback verified **backup checksum matches original** and **current canonical checksum matches receipt**, with no other GPU row changed. The scheduled GLM task and services were untouched.

## Ownership and future safe use

GPU2 has been returned to the **available lease pool**, not granted to a new worker. Future Tensor64 or GLM inference must obtain a **fresh holder-specific canonical lease** and pass actual resource/event/driver admission before compute. GPU0 DeepSeek and GPU1 Tensor64 assignments are unchanged; GPU2 is available as additional capacity on explicit authorized dispatch.

**Residual risk to fix separately:** the legacy `WRX-GLMEngine` manual task invokes `serve-glm-sweep.sh` and has no observed lease-acquisition guard in that entrypoint. It has no active schedule, so does not currently reclaim GPU2. Before enabling auto-boot GLM or scheduling overlapping GPU2 experiments, add an owner/lease-aware admission wrapper instead of silently restoring the old permanent holder. Do not disable the task or modify unrelated services in this operation.

**Rollback:** full previous canonical file is backed up privately, but any restore must be a NEW exact, locked, verified CAS against the **then-current** GPU2 row with checks that no other worker has acquired GPU2. Never blindly overwrite the lease file from backup.

**No new CUDA job, GPU model load, process termination, task disable, or cloud spend** in this GPU2 release operation. This result belongs to existing Tensor64/WRX resource coordination, not a new queue/project.
