# Progress — N64 runtime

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
- Slice 01-sc64-fault: blocked on the owner's read of the staged screen-readout table (held row qitem-20261027135044-5d803766153ea184, parked on the owner). t64-n64-runner stays idle by design; no hardware action until the numbers arrive.
- Slices 02 and 03 wait on slice 01.
