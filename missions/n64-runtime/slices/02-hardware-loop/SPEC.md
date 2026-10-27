---
id: OPR.99.0.2.2
slice: 02-hardware-loop
mission: n64-runtime
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Run registered predictions on the physical console under the SC64 lock with the strict verifier, and keep raw evidence private."
depends_on: []
---

# Slice 02 — Hardware loop

## Intent

Run registered predictions on the physical console under the SC64 lock with the strict verifier, and keep raw evidence private.

## Mini-requirements

1. Every console run executes a prediction (Tick, the event simulator) already committed before the run, under the SC64 lock (`scripts/sc64_lock.py`), through t64-n64-runner on a queue row from t64-lead. No registered prediction, no run.
2. Results are checked by the strict verifier (`experiments/t64_quality/verify_trained_G3_physical_sram_v1.py` or its resident-block siblings), which never touches the console. Raw SRAM, ROMs, logs and receipts stay under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/<run>/`, never in Git; failed runs are preserved.
3. Each result is labelled strict analyzer-grade PHYS, or "PHYS screen summary, not analyzer-grade" for an owner-read screen. Open probe: the multi-position RSP INT4 GEMV cost per position at M = 1, 2, 4, 8 (ABBA samples), which waits on slice 01 for host-readable results.

## Proof contract

- [ ] One run.json per session (purpose, ROM sha256 and size, repo pin, port, start and finish UTC, status, upload and readback checks, teardown) beside its stdout and stderr, and a receipt to t64-lead: result, one line of evidence, artifact path.
- [ ] Per run: the prediction's commit hash precedes the run, the strict-verifier output is attached, and the prediction is scored afterwards.

## Question

What does the physical console actually measure for each registered prediction, and does the strict verifier accept it?

## Source

Skill `z-agent-tensor64-hil`; `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`; the seat's own procedure in `/Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/openrig/topology/rigs/t64/seats/t64-n64-runner/CRAFT.md`.

## Findings

Nothing measured in this scaffold yet. Results land in PROGRESS.md as they are captured; evidence goes under proof/

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
