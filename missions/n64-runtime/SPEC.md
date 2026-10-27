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

- `01-sc64-fault`: guest runs but the host gets no guest USB packets; the owner's screen read of the staged readout ROM is outstanding (held queue row).
- `02-hardware-loop`: the SC64 lock, strict verifier and run-log procedure are in place; the multi-position probe (M = 1, 2, 4, 8) waits on slice 01.
- `03-bit-exact-deployment`: no champion variant fits strict RDRAM yet (see mission lightning-teacher-match, slice 03).

Seats: t64-lead owns scope and the owner relay; t64-n64-runner touches the console only on a registered prediction, starts on demand and spins down after 55 minutes idle. Neural Composer stays parked (`docs/PARKED.md`).

## Status

Scaffolded with its proof contracts; no slice has captured proof yet.

---

> Work from this `SPEC.md`; keep durable acceptance state in `PROGRESS.md`
> and context that does not belong in the contract in `NOTES.md`. Load the
> `mission-slice-sop` skill for the operating procedure. Conventions SSOT:
> `docs/reference/sdlc-conventions.md` (installed:
> `$OPENRIG_HOME/reference/sdlc-conventions.md`).
