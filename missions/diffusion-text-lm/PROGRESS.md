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
