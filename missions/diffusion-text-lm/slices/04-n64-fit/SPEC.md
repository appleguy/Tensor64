---
id: OPR.99.0.3.4
slice: 04-n64-fit
mission: diffusion-text-lm
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "If the screen survives, define the first buildable diffusion variant for the console: memory plan, kernel and sampler work, and its own quality contract."
depends_on: [OPR.99.0.3.3]
---

# Slice 04 — Console fit

## Intent

If the screen survives, define the first buildable diffusion variant for the console: memory plan, kernel and sampler work, and its own quality contract.

## Gate

Starts only after slice 03 shows a surviving variant. Until then this slice is a placeholder and no console time is used.

## Mini-requirements

1. A byte-level memory plan for the variant (block activations, prefix and current-block KV, denoising state, staging buffers) against the strict high-water policy, checked against a linker map of a real build rather than the estimator alone.
2. The kernel and sampler work: a production-shaped M-position INT4 kernel (shared with the multi-position work in the n64-runtime mission), the mask, step schedule, token selection and block commit on the VR4300, and a Tick-ready input table naming the events Tick does not yet model.
3. Its own quality contract and fixed-point console reference: a diffusion sampler cannot claim bit-exact output against the autoregressive golden, so the reference and the acceptance test are defined here.
4. A recommendation: build, or stop with the reason.

## Proof contract

- [ ] Memory plan with the real high-water check and the Tick-ready input table, captured via `rig proof add … --evidences`.
- [ ] Quality contract and fixed-point reference definition, reviewed by t64-reviewer.

## Question

What exactly would we have to build to run the surviving variant on the console, and does it fit?

## Source

Slice 03's result; `missions/n64-runtime/` (the console path, strict verifier and SC64 lock belong to that mission and t64-n64-runner); the desk study's cost model and Tick-inputs table. Territory: new files under `docs/research_notes/diffusion/`; no console runs from this mission.

## Findings

Nothing captured yet.

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
