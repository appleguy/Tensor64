---
id: OPR.99.0.2.1
slice: 01-sc64-fault
mission: n64-runtime
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Restore the guest-to-host data path on the SummerCart64, or localise the fault to a part the owner must act on."
depends_on: []
---

# Slice 01 — SC64 guest data fault

## Intent

Restore the guest-to-host data path on the SummerCart64, or localise the fault to a part the owner must act on.

## Mini-requirements

1. Known state: guest ROMs run (magenta, RDRAM green, USB init green, toggle green and cyan) but the host receives no guest USB packets. After the owner's reported RESET, 20 SRAM and SDRAM readback rounds of the staged screen-readout ROM (sha 0e7cae96bc1c...) showed no T64MBOX1 magic, counter or checksum, so a guest that never started cannot yet be told apart from guest writes that fail.
2. Separate those two causes using the passive USB debug listener and the documented read-only SRAM and SDRAM downloads, all under the SC64 lock. No firmware, bootloader, flash or SD writes.
3. A physical RESET, power-cycle or reseat is asked of the owner only as a selector with a default, relayed through t64-lead and advisor-lead.

## Proof contract

- [ ] A guest-originated USB packet, or a mailbox readback with T64MBOX1 magic, counter and checksum, captured under the lock with a run.json; or a fault-localisation note naming the part the owner must act on, with the run evidence behind it.
- [ ] The owner's read of the staged screen table (held row `qitem-20261027135044-5d803766153ea184`) logged as "PHYS screen summary, not analyzer-grade", never as strict evidence.

## Question

Why does the host get no data from the guest, and what is the smallest fix or owner action?

## Source

`docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md`; `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/` (screen-readout BUILD.md and the rdram-usb-diagnostics runs); `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/final-20261027/native-console-runner.md`.

## Findings

Nothing measured in this scaffold yet. Results land in PROGRESS.md as they are captured; evidence goes under proof/

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
