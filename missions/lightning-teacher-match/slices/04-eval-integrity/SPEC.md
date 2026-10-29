---
id: OPR.99.0.1.4
slice: 04-eval-integrity
mission: lightning-teacher-match
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Keep every score honest: disjointness receipt, leakage reruns, freeze gates and clear reporting of independent-review status."
depends_on: []
---

# Slice 04 — Evaluation integrity

## Intent

Keep every score honest: disjointness receipt, leakage reruns, freeze gates and clear reporting of independent-review status.

## Mini-requirements

1. The item-level train, selection, confirmation and lockbox disjointness receipt over the Q16 mix re-encoded with tokenizer 1888c859, covering the 178 locked-prompt hits and subspan overlap, or saying exactly what stays untested. The owner selected Lightning, so the Qwen-versus-Lightning comparison is no longer needed; every score we do report stays UNCLEAN until the disposition and a clean panel selection exist. Held-out and locked evaluations never train.
2. Leakage reruns on the repaired scripts (commit a1f5fff1 on main, plus the leakage_v2 patch verified in scratch), with the two corpus tests that fail on the task venv's tokenizers version resolved or listed.
3. The Lightning 16K freeze packet (`experiments/teacher_transfer_v1/lightning16k_freeze_packet_draft_v1.md`, last review NO-GO) re-reviewed at its boundary. Risk percentages are a qualitative ranking, not calibrated gates; Engram size and read counts are labelled ANALYTIC and need a random-I/O or bank-map proof; any ~90M label needs an inclusion list. Freeze only when the owner selects the exact screen and data.
4. State the independent-review status for each result entering the ledger or an owner report; when a result has not received independent review, say so. Independent t64-reviewer or second-vantage verdicts are not prerequisites. Report both full and unflagged panels.

## Proof contract

- [ ] Disjointness receipt file with manifest hashes (keyed-HMAC sidecars, raw text never in Git), with independent-review status stated explicitly.
- [ ] Freeze GO or NO-GO note records the owner's direction not to use an independent reviewer; no independent sign-off is required.

## Question

Can every score we report be interpreted: are the panel boundaries and residual limitations explicit, and is independent-review status stated?

## Source

`/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/data-to-training-handover.md` (receipt commit 0bcfaabd; its “leakage hold still open” note is the 2026-10-27 source state, superseded as an operational gate by the owner direction on 2026-10-29, SCO-109 interaction `781850e2`); `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/reviewer/RESULT.md` (rolling review state).

## Findings

Nothing measured in this scaffold yet. Results land in PROGRESS.md as they are captured; evidence goes under proof/

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
