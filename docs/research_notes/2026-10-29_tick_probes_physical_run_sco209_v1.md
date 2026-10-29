# Tick probes on the real console: CPU pipeline and vector-unit pairing (SCO-209 runner, Lead run)

**Evidence: PHYS diagnostic / UNCLEAN. No independent review. No timing, speed or model claim; scoring against the frozen predictions is a separate task (SCO-211).**

Run by the Tensor64 Lead on 2026-10-29 under the shared SC64 lock, with the strict runner added in SCO-209
(`scripts/run_rdram_probe_physical.py`, commits `1da11685`, `f83f4475`). Console `SC64A9NQ69`, NTSC, 8 MiB RDRAM. The
frozen predictions had been committed before either run (`457275c5` CPU, `99b74620` RSP).

## What happened

| Item | CPU pipeline probe | Vector-unit (RSP) pairing probe |
|---|---|---|
| Start / end (UTC) | 15:58:30Z / 15:58:37Z | 15:59:13Z / 15:59:23Z |
| ROM SHA-256 | `5b68b12f...f006` (770,048 bytes) | `ba904c0b...ad88` (1,458,176 bytes) |
| ROM readback equal to upload | yes (readback SHA equals ROM SHA) | yes |
| Guest completion line | `T64CPU,DONE,samples=1848,errors=0,crc32=1fc73172` | `T64RSPPAIR,DONE,status=passed,pairs=1078,rows=2156,crc32=af97d335` |
| Strict verifier | passed (twice: guest transcript, then UUID-bound raw capture) | passed (all 2,156 rows) |
| Raw capture SHA-256 | `bc5adc1f28104cf4f891e85de86c153114619c6d63914305bffe68a8bbe1adbd` | `aa5b1f9146811b74fdd0bf2f9f6dbf237cc830af58f4a5836e0d9cb4bdb04a7b` |
| Teardown | parked on idle ROM `019da4e5`, lock free | same |
| Boots | 1 | 1 |

Private captures (not in Git): `/Volumes/NVM/Tensor64-Private/working/physical-sc64/sco-209/{cpu-pipeline-ident-20261029,rsp-pairing-ident-20261029}/`
plus the runner logs `cpu-run.log` (SHA-256 `87ee55b09bfb36779cab944fa3c55385a848f64fee8443bf584666b8ed9b37ce`) and `rsp-run.log` (SHA-256 `1a79cfdd4c31baa415a9faafa8c969ea08bf48888e70c383bd1352f13092cfdd`).

## Procedure notes and slips

- **First CPU attempt never reached the console.** The repository guard `scripts/check_upstream_main_only.sh` could not list the remote's branches from
  this sandbox and refused to run (exit 2). The log is kept as `cpu-run-attempt0-guard-refused.log`. I reran with the guard's documented
  offline mode, `T64_OFFLINE_PREFLIGHT=1`, which still requires that local `main` is the only branch (it passed). Both probes ran in that mode.
  This does not affect the captured bytes, but it means the remote-branch check was not performed on 2026-10-29 at 15:58Z.
- No firmware, voltage, reset or power change. The runner used no save memory for these probes.
- Interval and apparatus limits are those recorded in each `run_meta.json` (CP0 Count clock, VI scan-out off for the CPU probe, USB logging after timing,
  clock calibration not independent).

## What this does and does not say

- The probes ran to completion on hardware, the guest's own checks passed and the strict verifiers accepted the captures. That is **integrity only**.
- It does not show that Tick's predictions hold. The CPU freeze makes no numeric claim for branch recovery, store-buffer behavior, uncached instruction fetch or
  CP0-read interlocks. The RSP freeze defines its own pass rules. Scoring is SCO-211, host-only, blind to any tuning.
