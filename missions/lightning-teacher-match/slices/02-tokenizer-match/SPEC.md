---
id: OPR.99.0.1.2
slice: 02-tokenizer-match
mission: lightning-teacher-match
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Pre-register and judge the ways to put teacher knowledge on the 16K vocabulary, by paired shared-byte bits per byte on held-out windows."
depends_on: []
---

# Slice 02 — Tokenizer match

## Intent

Pre-register and judge the ways to put teacher knowledge on the 16K vocabulary, by paired shared-byte bits per byte on held-out windows.

## Mini-requirements

1. The rebuilt Lightning-matched 16K tokenizer (sha 1888c859) pinned, and the Q16 mix re-encoded with it; the re-encode feeds the disjointness receipt in slice 04.
2. A pre-registered comparison, committed before any run: first-piece projection plus plain cross-entropy (the production arm and control) against the healed-teacher challenger, judged on held-out windows by paired shared-byte bits per byte against the fixed 0.010 minimum gain (the owner's standing bar), with a second seed. The champion MoE + Engram family stays; only this Lightning 16K candidate reopens it, against matched dense and shared-loop comparators and the rank-128-versus-dense head bound.
3. A CE-only control request (seeds 1996, 1997, 2027; pinned data, architecture, trainer) written for t64-lead to send to wrx-lead, unfrozen until the owner selects.
4. A healing state-divergence result giving a go or no-go for GPU T2 against the 0.010 bar (T1 head-only healing did not recover on the Dory 16-document subset: HOST, 1.3600 against T0 1.3575, native 0.9885).
5. Owner direction (Lightning is the only teacher): the 16,384-entry tokenizer chosen for the easiest teacher adaptation, by pre-registered candidates and the copy-only gap on the Dory proxy (baseline +0.369 bits per byte), with its bytes-per-token cost stated; then the adaptation start package: a vocab-swap builder (embedding and head rows from the local BF16 teacher by exact token match) and the adaptation request file for wrx-lead.

## Proof contract

- [ ] Prediction commit hash precedes each run; results for both arms with paired per-document bits per byte and the stated gain, or every affected score reported UNCLEAN.
- [ ] Re-encode receipt (tokenizer sha, row counts, aligned and unaligned share) and the CE-only request file.
- [ ] Healing go or no-go note with the evidence behind it.

## Question

Does the teacher's knowledge reach the 16K vocabulary better by projection plus cross-entropy, or by healing the teacher for our tokenizer, by more than 0.010 bits per byte?

## Source

Plan note sections 3 to 6; `experiments/teacher_transfer_v1/` (projection map, freeze packet draft); `docs/research_notes/chatgpt_tasks_20261027/answers/` (proposals, not results).

## Findings

Nothing measured in this scaffold yet. Results land in PROGRESS.md as they are captured; evidence goes under proof/

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
