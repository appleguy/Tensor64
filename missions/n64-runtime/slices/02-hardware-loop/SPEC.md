---
id: OPR.99.0.2.2
slice: 02-hardware-loop
mission: n64-runtime
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Measure the physical console under the SC64 lock, preserve raw evidence, and compare with Tick when useful."
depends_on: []
---

# Slice 02 — Hardware loop

## Intent

Measure the physical console under the SC64 lock, preserve raw evidence, and compare with Tick when useful.

## Mini-requirements

1. t64-lead may route a console probe when it helps answer a hardware question. Tick prediction is optional and must never block acquisition. Every console touch uses the shared SC64 lock (`scripts/sc64_lock.py`), bounded session and recovery procedure, and private raw capture storage.
   For the owner-directed RDRAM timing ladder, the planned experiment changes documented timing fields on the console. A boot-timing comparison and address-isolation preflight may run in the same write-enabled session; neither requires a separate read-only console run or a Tick/strict-verifier preregistration gate. Stop a particular timing write if its runtime isolation check fails, then repair that ROM.
2. Record ROM/source identity, what the probe did, raw output, success or failure, and any available integrity checks. Run a strict offline verifier when one exists; failure or absence limits the evidence claim but does not retroactively forbid a capture. Raw SRAM, ROMs, logs and receipts stay under `/Volumes/NVM/Tensor64-Private/working/physical-sc64/<run>/`, never in Git; failed runs are preserved.
3. Label each result by its actual evidence: verified physical measurement when integrity checks pass, or diagnostic/partial physical capture with the exact limit. If Tick was run before capture, retain and score that prediction separately. The multi-position RSP INT4 GEMV cost per position at M = 1, 2, 4, 8 remains an open probe.

## Proof contract

- [ ] One run.json per session (purpose, ROM sha256 and size, repo pin, port, start and finish UTC, status, upload and readback checks, teardown) beside its stdout and stderr, and a receipt to t64-lead: result, one line of evidence, artifact path.
- [ ] Per run: record the integrity result and evidence label. If a Tick prediction was used, record its revision and score it afterward; a missing prediction is not a run failure.

## Question

What does the physical console actually measure for each registered prediction, and does the strict verifier accept it?

## Source

Skill `z-agent-tensor64-hil`; `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`; the seat's own procedure in `/Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/openrig/topology/rigs/t64/seats/t64-n64-runner/CRAFT.md`.

## Findings

Nothing measured in this scaffold yet. Results land in PROGRESS.md as they are captured; evidence goes under proof/

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
