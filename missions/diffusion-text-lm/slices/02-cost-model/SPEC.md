---
id: OPR.99.0.3.2
slice: 02-cost-model
mission: diffusion-text-lm
status: wip
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Find, from the measured console tile costs and the student geometry, the block width and denoising-pass region where block diffusion decoding could beat autoregressive decoding on the Nintendo 64."
depends_on: []
---

# Slice 02 — Cost model

## Intent

Find, from the measured console tile costs and the student geometry, the block width and denoising-pass region where block diffusion decoding could beat autoregressive decoding on the Nintendo 64.

## Mini-requirements

1. A break-even table over block width M and denoising passes K, ANALYTIC, with its formula: streamed bytes per output about K x W / M, work per output about K x F plus block attention and sampler work, scratch and block KV against the strict RDRAM high-water policy (7,597,480 B), on the champion student geometry named in the plan note. State every input and its label.
2. Use the measured console tile costs as the per-position floor: cost per 32x64 tile about 494.56 + 663.01 x M ticks (PHYS screen summary and the host-read mailbox table, diagnostic, not analyzer-grade; per position 21.4, 32.0 and 37.4 percent below M=1 at M=2, 4, 8). Say plainly what these numbers do not cover (a production-shaped M-position kernel, sampler and remask work on the CPU, per-step reloads).
3. The table is committed before slice 03 produces any result, with the region where diffusion could win, the region where it cannot, and the tokens-per-second ceiling in each, labelled ANALYTIC. No Tick prediction is claimed without calibration.
4. A kill statement: the K over M above which the route is dead on bytes alone.

## Proof contract

- [ ] Pre-registered break-even table and formula note under `docs/research_notes/diffusion/`, committed with its date before any slice 03 run, captured via `rig proof add … --evidences`.
- [ ] t64-reviewer re-derives at least three cells of the table from the stated inputs and records agreement or corrections.

## Question

For which block widths and denoising-pass counts does block diffusion decoding beat one autoregressive pass on this console, and by how much at best?

## Source

`docs/research_notes/2026-10-27_multi_position_decode_study_v1.md` (cost model, section 4 and the Tick-inputs table); `docs/research_notes/2026-10-27_rsp_multipos_i4_screen_readout_v1.md`; `missions/n64-runtime/slices/01-sc64-fault/proof/`; `docs/research_notes/tick_multi_position_preregister_v1.md` (its diffusion row); the Tick source for what its events already cover. Territory: new files under `docs/research_notes/diffusion/` and this slice's `proof/`; read-only elsewhere (Tick and console code are other lanes: read, do not edit). Mac CPU only; no GPU, no console, no spend.

## Findings

Nothing captured yet.

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
