# Progress — Diffusion text model

> Durable acceptance state for this mission. In-process steps belong in the
> working agent's todo tool. See the `mission-slice-sop` skill and the
> conventions SSOT (`docs/reference/sdlc-conventions.md` in the repo,
> `$OPENRIG_HOME/reference/sdlc-conventions.md` when installed).

## Acceptance

- [ ] Scope complete (all slices shaped)
- [ ] Implementation in progress
- [ ] QA / review pass
- [ ] Merge / ship

## Routing
- Slices 01-landscape and 02-cost-model are ready and independent; they go to the diffusion researcher seat once operator-agent has it running (seat request filed 2026-10-27).
- Slice 03-small-scale-screen waits on 01 and 02 (kill gate); GPU only through a lease window. Slice 04-n64-fit waits on 03.

## Gate call (t64-lead, 2026-10-27 22:29Z, after both slices returned and were independently reviewed)
- Slice 01 = NEEDS-MORE (reviewer PASS on 7 numbers; KILL not supported by a bounded literature screen). Slice 02 = ANALYTIC table (reviewer AGREE on 3 cells): bytes win only where K<M, no cell fits the strict RDRAM tier (champion estimate 9,551,768 B vs 7,597,480 B before diffusion scratch), and the optimistic compute ceiling beats AR only for K below 1.272 / 1.472 / 1.597 at M=2 / 4 / 8.
- Slice 03 gate (CONTINUE-TO-SCREEN plus a K<M region that fits RDRAM) is NOT met: slice 03 does not start and no GPU lease is requested. The route is parked, not killed. Reopen only on (a) published or new evidence of AR-quality text at K near 1 with M>=2, or (b) a layout that fits strict RDRAM. Slice 04 stays gated on 03.
- Open follow-ups: author corrections to the slice 02 note and proof stub, reviewer date placeholders (rows in the researcher and reviewer queues).
