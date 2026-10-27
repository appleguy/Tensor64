---
id: OPR.99.0.1
mission: lightning-teacher-match
stage: wip
verified: 2026-10-27 against scaffold (rig scope create)
created: 2026-10-27
intent: "Build the Tensor64 student around matching the Nemotron-3.5-Lightning-30B-A3B Base teacher with the Lightning-matched 16K tokenizer, and show by measurement that the match is as effective as we can make it."
depends_on: []
---

# Mission — Lightning teacher match

## Intent

Build the Tensor64 student around matching the Nemotron-3.5-Lightning-30B-A3B Base teacher with the Lightning-matched 16K tokenizer, and show by measurement that the match is as effective as we can make it.

## Slices

- `01-teacher-quant-cache`: waits on wrx-lead's start time for the first Lightning measurements; cache writer and validator exist on Mac CPU, with no Lightning rows yet.
- `02-tokenizer-match`: projection map and rebuilt 16K tokenizer built; pre-registered comparison not yet frozen.
- `03-student-iterations`: no champion RDRAM variant fits strict (ANALYTIC and SIM); levers are listed in plan note 6c.
- `04-eval-integrity`: disjointness receipt and leakage rerun still open; the freeze packet's last review is NO-GO.

Seats: t64-lead owns scope and integration; t64-training runs slices 01 (cache half), 02 and 04's inputs; t64-reviewer judges slice 04. Queue rows carry the tags `project:tensor64` and `slice:<id>`.

## Status

Owner decision (10-27, detail in slices 01-teacher-quant-cache and 02-tokenizer-match): evaluations are over and Nemotron-3.5-Lightning-30B-A3B Base is the selected teacher; Qwen is no longer an option. The owner also asked for the 16K tokenizer to match the teacher as closely as possible, then for the teacher to be adapted to it. Slice 04 has its first proof (receipt reproduced); no other slice has captured proof yet. The plan of record is `docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md`.

---

> Work from this `SPEC.md`; keep durable acceptance state in `PROGRESS.md`
> and context that does not belong in the contract in `NOTES.md`. Load the
> `mission-slice-sop` skill for the operating procedure. Conventions SSOT:
> `docs/reference/sdlc-conventions.md` (installed:
> `$OPENRIG_HOME/reference/sdlc-conventions.md`).
