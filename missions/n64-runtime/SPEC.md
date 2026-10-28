---
id: OPR.99.0.2
mission: n64-runtime
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Get a coherent model generating at 1.0 tokens per second or better on the physical Nintendo 64, using CPU, RSP, PI bus, cartridge storage and RDRAM together, with bit-exact receipts."
depends_on: []
---

# Mission — N64 runtime

## Intent

Get a coherent model generating at 1.0 tokens per second or better on the physical Nintendo 64, using CPU, RSP, PI bus, cartridge storage and RDRAM together, with bit-exact receipts.

## Slices

- `01-sc64-fault`: restore or localize the guest-to-host SummerCart64 data path; use current proof rather than the old screen-read handoff as a global gate.
- `02-hardware-loop`: measure the real machine under the SC64 lock, preserve raw evidence and label the verified scope. Tick is optional. The RDRAM timing-write ladder and production-shaped multi-position RSP probe are active work.
- `03-bit-exact-deployment`: integrate a candidate that fits the physical memory and cartridge schedule and generates at least 1.0 actual token/s; coordinate with teacher-match and diffusion results.

Seats: t64-lead owns scope and the owner relay; t64-n64-runner touches the console only on a lead-routed exact ROM, purpose, bounded session and stop condition. A registered Tick prediction is optional. Neural Composer stays parked (`docs/PARKED.md`).

## Status

The hardware loop has captured physical RDRAM baseline and timing-write evidence, with raw provenance and limits in slice 02 NOTES. Production-shaped Q6 remains not registerable under the current candidate; do not treat earlier diagnostic screen summaries as its measured result. Bring decision-changing physical and Tick results into the project's existing Pro architecture discussion, then convert useful options into bounded local experiments. Read slice PROGRESS and NOTES for live run state.

---

> Work from this `SPEC.md`; keep durable acceptance state in `PROGRESS.md`
> and context that does not belong in the contract in `NOTES.md`. Load the
> `mission-slice-sop` skill for the operating procedure. Conventions SSOT:
> `docs/reference/sdlc-conventions.md` (installed:
> `$OPENRIG_HOME/reference/sdlc-conventions.md`).
