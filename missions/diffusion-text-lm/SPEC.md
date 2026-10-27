---
id: OPR.99.0.3
mission: diffusion-text-lm
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Find out by measurement whether a masked or block diffusion language model can beat the autoregressive student at quality per token on the Nintendo 64 at 1 token per second or better, and if it can, name the first buildable variant and its console fit."
depends_on: []
---

# Mission — Diffusion text model

## Intent

Find out by measurement whether a masked or block diffusion language model can beat the autoregressive student at quality per token on the Nintendo 64 at 1 token per second or better, and if it can, name the first buildable variant and its console fit. The project objective stays the root `SPEC.md`: a coherent language model at 1 token per second or better using all the machine resources; this mission serves it and does not replace the Lightning-teacher path.

## Why this exists

The console is bound by streamed weight bytes. A block diffusion model refines M positions with one weight pass per denoising step, so its streamed bytes per output are about K x W / M (K denoising passes, W bytes per position pass). That beats one autoregressive pass only when M is larger than K, and quality has to hold at that K. The 10-27 desk study (`docs/research_notes/2026-10-27_multi_position_decode_study_v1.md`, section 4) ranked diffusion fourth of four multi-position routes and named its cheapest falsifier; this mission runs that falsifier properly. An earlier owner question (10-27 about 2 AM) got a bounded desk study and no lane; the owner has now asked for a research effort.

## Slices

- `01-landscape`: what primary sources show at small scale, which weights and code exist, how a causal teacher could supervise a diffusion student. Desk work, no compute.
- `02-cost-model`: break-even region in block width M and denoising passes K from the measured console tile costs. Analytic, registered before any result.
- `03-small-scale-screen`: matched tokens and compute, our tokenizer and data, block diffusion against autoregressive. Gated on 01 and 02; GPU time only through a lease window.
- `04-n64-fit`: memory plan, kernels, sampler, quality contract for the first buildable variant. Gated on 03.

## Rules of this mission

- Kill criteria are part of every slice: stop and say so when the evidence kills the route; a negative result is a finished result.
- Labels on every number: FACT (read from a primary source, with URL and date), ANALYTIC, SIM, HOST, PHYS. No Tick prediction is claimed without calibration.
- Likelihood bounds from diffusion models are not comparable to autoregressive likelihoods; the comparison metrics are fixed in writing before any run (slice 03).
- No GPU use without a lease window agreed through t64-lead and wrx-lead; no rented compute or other spend without the owner's typed go with a cap; no console time (physical runs go through the n64-runtime mission and t64-n64-runner).
- The diffusion researcher does not touch the Lightning slices or WRX; it reads their results.

## Seats

t64-lead owns scope, routing and integration. The diffusion researcher seat (new pod, requested from operator-agent) works slices 01 and 02 and writes the slice 03 and 04 plans; t64-reviewer judges proof independently; GPU work for slice 03 is routed through t64-lead to wrx-lead and t64-training's lease, not done by the researcher. Queue rows carry `project:tensor64` and `slice:<id>`.

## Status

Launched 2026-10-27 at the owner's request. Slice 01 and 02 can start at once; nothing has been measured. Mission status is active; the first return is slice 01's verdict.

---

> Work from this `SPEC.md`; keep durable acceptance state in `PROGRESS.md`
> and context that does not belong in the contract in `NOTES.md`. Load the
> `mission-slice-sop` skill for the operating procedure. Conventions SSOT:
> `docs/reference/sdlc-conventions.md` (installed:
> `$OPENRIG_HOME/reference/sdlc-conventions.md`).
