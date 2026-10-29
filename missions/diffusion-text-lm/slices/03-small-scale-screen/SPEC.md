---
id: OPR.99.0.3.3
slice: 03-small-scale-screen
mission: diffusion-text-lm
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Test at matched tokens and compute, on our tokenizer and data, whether a small block diffusion model reaches autoregressive quality with fewer denoising passes than block width."
depends_on: [OPR.99.0.3.1, OPR.99.0.3.2]
---

# Slice 03 — Small-scale screen

## Intent

Test at matched tokens and compute, on our tokenizer and data, whether a small block diffusion model reaches autoregressive quality with fewer denoising passes than block width.

## Gate

Starts only when slice 01's verdict is CONTINUE-TO-SCREEN and slice 02 shows a region with K smaller than M that fits RDRAM. If either kills the route, this slice closes as not run with the reason.

## Mini-requirements

1. A written protocol committed before any run: model sizes (the desk study suggests 100M to 200M parameters; fix the size from slice 02's geometry), matched training tokens and compute against an autoregressive control on our 16K tokenizer and training mix, seeds, and the metric list. Metrics must not compare incomparable likelihoods: a diffusion likelihood is a bound and is labelled as one; add a held-out task score and a generation-quality measure with a fixed judge, each with a bootstrap interval.
2. The teacher path decided and written: train on token ids with the diffusion objective (teacher-sampled text allowed), query the Lightning teacher on corrupted contexts (extra cost, not covered by the clean-context cache), or convert an autoregressive checkpoint. The Lightning slices are not touched.
3. A pilot at 30M parameters or less on the Mac (CPU or Metal) before any GPU window, to prove the pipeline and the metrics.
4. Results table with intervals, the verdict (survives with the smallest K that holds quality, or dies), and the compute actually used.

## Proof contract

- [ ] Protocol and metric list committed before the first run; pre-registration commit cited in the result.
- [ ] Result table with intervals, and t64-reviewer's independent rerun of the evaluation (not the training) with agreement or corrections.

## Question

At student scale, on our data, does block diffusion hold autoregressive quality with K smaller than M?

## Source

Slice 01's findings note and slice 02's table; the Stage A panel and tokenizer from the Lightning slices (read-only); the training mix under the existing leakage and disjointness rules (the teacher-comparison findings remain `UNCLEAN / owner-accepted residual risk`; they are not an operational hold and this slice does not change them). Territory: new files under `docs/research_notes/diffusion/`, new experiment code under `experiments/diffusion_lm/`, this slice's `proof/`. GPU time only through a lease window agreed by t64-lead, wrx-lead and t64-training (the two 4090s are in use for the Lightning quantization frontier); no rented compute or other spend without the owner's typed go with a cap; no console.

## Findings

Nothing captured yet.

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
