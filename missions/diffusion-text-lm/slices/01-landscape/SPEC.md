---
id: OPR.99.0.3.1
slice: 01-landscape
mission: diffusion-text-lm
status: wip
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Establish from primary sources whether a masked or block diffusion language model has matched an autoregressive one at small scale, at what number of denoising passes per block, and what open weights and code exist."
depends_on: []
---

# Slice 01 — Landscape

## Intent

Establish from primary sources whether a masked or block diffusion language model has matched an autoregressive one at small scale, at what number of denoising passes per block, and what open weights and code exist.

## Mini-requirements

1. A source table of at least eight primary sources (papers, model cards, code) covering masked, block and few-step or consistency-distilled text diffusion. For each: scale, training tokens, block width M, denoising passes K, the claimed quality against an autoregressive model at equal parameters and tokens, and the metric used. Every number labelled FACT with URL, revision or version and read date.
2. The evidence on the break-even question: the K over M that published small models need to hold quality, against our condition (streamed bytes beat autoregressive only when M is larger than K).
3. Which open weights and training code could run on a Mac or one 4090 (license, size, tokenizer, trained from scratch or converted from an autoregressive checkpoint), and what is known about converting an autoregressive checkpoint and about supervising a diffusion student from a causal teacher (the Lightning teacher is causal; its logits describe clean left-to-right contexts, not masked ones).
4. A verdict with the evidence: KILL, CONTINUE-TO-SCREEN, or NEEDS-MORE (name exactly what is missing).

## Proof contract

- [ ] Findings note under `docs/research_notes/diffusion/` (source table, break-even evidence, candidates, verdict), captured via `rig proof add … --evidences`.
- [ ] t64-reviewer independently checks at least five cited numbers against their primary sources and records pass or the corrections.

## Question

Has anyone shown a text diffusion model holding autoregressive quality at small scale with fewer denoising passes than block width, and is there a base we can build on?

## Source

Start from section 4 of `docs/research_notes/2026-10-27_multi_position_decode_study_v1.md` (an unreviewed desk study; treat as leads, verify each against the primary source). Then arXiv, Hugging Face model cards and code repositories. Territory: new files under `docs/research_notes/diffusion/` and this slice's `proof/`; read-only elsewhere. No GPU, no WRX, no console, no spend. Private corpora and raw training text never enter Git or a note.

## Findings

Nothing captured yet.

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
