---
id: OPR.99.0.1.4
slice: 04-eval-integrity
mission: lightning-teacher-match
status: placeholder
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Keep every score honest: disjointness receipt, leakage reruns, freeze gates and an independent reviewer verdict before a result enters the ledger."
depends_on: []
---

# Slice 04 — Evaluation integrity

## Intent

Keep every score honest: disjointness receipt, leakage reruns, freeze gates and an independent reviewer verdict before a result enters the ledger.

## Mini-requirements

1. The item-level train, selection, confirmation and lockbox disjointness receipt over the Q16 mix re-encoded with tokenizer 1888c859, covering the 178 locked-prompt hits and subspan overlap, or saying exactly what stays untested. The owner selected Lightning, so the Qwen-versus-Lightning comparison is no longer needed; every score we do report stays UNCLEAN until the disposition and a clean panel selection exist. Held-out and locked evaluations never train.
2. Leakage reruns on the repaired scripts (commit a1f5fff1 on main, plus the leakage_v2 patch verified in scratch), with the two corpus tests that fail on the task venv's tokenizers version resolved or listed.
3. The Lightning 16K freeze packet (`experiments/teacher_transfer_v1/lightning16k_freeze_packet_draft_v1.md`, last review NO-GO) re-reviewed at its boundary. Risk percentages are a qualitative ranking, not calibrated gates; Engram size and read counts are labelled ANALYTIC and need a random-I/O or bank-map proof; any ~90M label needs an inclusion list. Freeze only when the owner selects the exact screen and data.
4. An independent t64-reviewer verdict before any result enters the ledger or an owner report, plus one bounded second vantage (Sol or ChatGPT High) at freeze gates that differs from the writer. Both full and unflagged panels are reported.

## Proof contract

- [ ] Disjointness receipt file with manifest hashes (keyed-HMAC sidecars, raw text never in Git) and t64-reviewer's independent rerun matching it, or its findings listed.
- [ ] Freeze GO or NO-GO note signed by t64-reviewer and the second vantage.

## Question

Can every score we report be trusted: are the panels disjoint from training, and does an independent reader reproduce the numbers?

## Source

`/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/data-to-training-handover.md` (receipt commit 0bcfaabd, leakage hold still open); `/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/night-20261027/reviewer/RESULT.md` (rolling review state).

## Findings

Nothing measured in this scaffold yet. Results land in PROGRESS.md as they are captured; evidence goes under proof/

---

> **How you work this slice (SOP):** conventions SSOT: `docs/reference/sdlc-conventions.md` (installed: `$OPENRIG_HOME/reference/sdlc-conventions.md`) — read its COMPONENT MENU first: your mission chooses the build path (the simple default flow · the wave model · the assigned rigorous overlay) and the planning rigor (the P0–P4 dial); do not assume the heavy flow unless your mission or dispatch assigns it. Full flow for the default path: the `mission-slice-sop` skill. The floor on every path: track on PROGRESS.md; evidence lands via `rig proof add` (never hand-placed); a slice is **not done** until its promised outcomes have evidence; verify with `rig scope audit`.
