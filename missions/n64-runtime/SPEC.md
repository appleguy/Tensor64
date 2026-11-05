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

## Current contract

Deliver the physical execution and fit proof for the November 30 convention experience in the root [SPEC.md](../../SPEC.md). **G1(a)** is five ≥128-committed-token physical runs at ≥1.0 token/s, host-replay identity and memory within the declared tier. **G1(b)** is the separate frozen convention panel: about 24–64-token answers stopping at EOS, with persona and factuality scored separately. Displayed reasoning counts as committed output. Source: [SCO-864 (Tensor64 major thread), decision-card G1](https://mac.local/SCO/issues/SCO-864#document-decision-card); [SCO-292 (physical convention demo)](https://mac.local/SCO/issues/SCO-292).

G3 exports a trained student with the tokenizer of record, per-run SHA and tokenizer cost included: ≤8,357,228 B and ≤1,000 ms/token at the stretch tier, strict tier reported separately; above 1,150 ms/token or 8,388,608 B means the decision-card dense pivot. The current tokenizer is per-teacher 16,384 IDs with English generation, input byte fallback and Markdown/thinking/control tokens; frozen Ultra16K is not the deliverable. Sources: decision-card G3 / Tokenizer scope; [SCO-303 (deployment fit)](https://mac.local/SCO/issues/SCO-303).

The booth offers a controller question menu plus a host USB keyboard relay over SC64; all inference runs on the N64. Source: owner booth-input decision in [SCO-864, Path to Nov 30](https://mac.local/SCO/issues/SCO-864#document-plan-nov30). Diffusion results are not a prerequisite for this November delivery; that mission waits until after November 30 (same plan, deferrals).

## Readiness and evidence

**`active` means in scope, not runnable**, for the mission and its slices. Actual artifact prerequisites, current assignment and exclusive SC64 admission determine the next run. Preserve the standing SC64 lock, ROM readback, private raw capture and stop conditions. A scaffold order or old status snapshot is not resource admission. Sources: [mission-hierarchy synthesis, Source-of-truth gaps](/Volumes/NVM/Vision/linked/tensor64-project_mission_hierarchy_synthesis.md); standing project instructions in [T-44 (source-of-truth repair)](https://mac.local/T/issues/T-44).

Physical measurements remain PHYS; host replay, emulator checks, Tick predictions and analytic fit retain their own labels. No result below is revised or promoted by this repair. Current queue/run state belongs to SCO-864 and assigned issues; this seat performs no hardware actions. Sources: T-44 scope; decision-card proof contracts.

## Superseded — 2026-11-05

The previous intent details, slice routing, status and OpenRig footer are retained as historical context. They do not override the current Paperclip assignments, root SPEC or November deferrals above.

<details>
<summary>Previous runtime mission snapshot (retained)</summary>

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

</details>
