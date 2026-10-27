---
id: OPR.99.0.1.3
slice: 03-student-iterations
mission: lightning-teacher-match
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Rank candidate student geometries by Tick before any ROM, and have a training configuration ready to consume the teacher cache."
depends_on: []
---

# Slice 03 — Student iterations

## Intent

Rank candidate student geometries by Tick before any ROM, and have a training configuration ready to consume the teacher cache.

## Mini-requirements

1. Candidate student geometries (16K head dense against rank-128, depth and loop reuse, FFN widths 960 to 1344 with the 4 KiB CPU-stage break open) ranked by Tick before any ROM. Every prediction is committed before the ROM or GPU run it predicts and scored after; timing comes from Tick or a measurement, never an LLM estimate.
2. RDRAM fit: no champion variant fits strict today (ANALYTIC and SIM, closest +20,976 B). Each surviving geometry has an export manifest with an allocation trace, or a chosen lever from plan note 6c; the dense 16K head is a quality upper-bound control only.
3. A training configuration ready to consume the teacher cache for each survivor. Console probes for survivors run only through the n64-runtime hardware-loop slice.

## Proof contract

- [ ] Tick prediction commit hashes precede every ROM or run they predict, with scoring after.
- [ ] Per survivor: export manifest with allocation trace (or the chosen lever) and the trainer command.

## Question

Which student geometries still hold 1.0 tokens per second on the console while carrying the most capacity the teacher match can use?

## Source

Plan note 6a to 6d; `codesign/event_sim/` (Tick); `docs/research_notes/2026-10-19_capacity_maximization_plan_v1.md`.

## Findings

Nothing measured in this scaffold yet. Results land in PROGRESS.md as they are captured; evidence goes under proof/

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
