# Planning iterations (Tensor64 Lead, started 2026-10-29)

Purpose: make long-horizon planning a repeatable loop that ends in measured evidence, not a one-off roadmap. `SPEC.md` stays the live statement of objective and standing gates; this file defines the loop, the ledgers it keeps, and the first iteration.

## 1. The loop

One iteration is 7 days during steady state and 24 hours during an overnight push (the loop is the same; only the clock changes). Each iteration produces `docs/iterations/YYYY-MM-DD_iteration-NN.md` with six sections, written in this order.

1. **Evidence review.** What changed since the last iteration. Every number carries a class: PHYS (physical console), EMU, SIM (Tick), HOST (CPU/GPU on the host), ANALYTIC (arithmetic), REPORTED (literature or a web reply), JUDGMENT. Pro and web replies are advice; they never become measurements.
2. **Bottleneck statement.** Re-derive the throughput bound as the minimum over the pipeline (PI stream, RSP compute, RDRAM and caches, CPU) and the fit bound against the strict RDRAM tier, from the latest accepted numbers. Say which term binds and which terms are not yet measured.
3. **Question ledger update.** Each open question has an id, the decision it can change, the cheapest experiment that answers it, and the class of evidence that would settle it. Questions are closed only by evidence of the stated class.
4. **Experiment queue.** Rank by expected information per cost (console time, GPU hours, Codex allowance, Lead attention). Every queued experiment has a preregistration (prediction before measurement; a Tick prediction when Tick covers the feature), a stop rule, and a named executor. A null result does not close a search; it triggers a competing-explanation row.
5. **Resource plan.** Codex allowance and model tier per lane, GPU leases, console sessions under the SC64 lock, Pro dialog slots (2 live threads, 20 new threads per day), and the clock (the Codex cutoff in force).
6. **Retrospective.** Score predictions made last iteration (Tick and human), list what Pro replies changed or did not change, and record what the loop itself should change.

## 2. Horizons

- **Now (24 h):** the executing task list, owned by the Lead in Paperclip. One writer per path, one owner per console session.
- **Next (the iteration):** items with a preregistration and an executor.
- **Later (quarter):** the pillars below with revive triggers for parked items (`docs/PARKED.md`). Nothing parked is forgotten; each has a trigger the evidence review checks.

## 3. Pillars and their standing questions

| Pillar | Standing questions | Primary evidence class |
|---|---|---|
| Runtime / physical (RDRAM, PI, RSP, CPU) | Is production Q6 multi-position correct on hardware? Which interference terms bind when PI, SP DMA, RSP and CPU run together? Which RDRAM/PI settings help at all (the competing-explanation suite)? | PHYS |
| Memory fit (strict RDRAM tier) | What is the smallest honest overage of each candidate with every live term pinned (ELF/linker map, heap, stack, KV, staging)? Which levers close it? | ANALYTIC to HOST to PHYS |
| Model and training | Does distillation from LFM2.5 beat the matched CE control on the frozen panel (paired shared-byte BPB)? How should the MoE, Engram tables and looped core be trained under KD? | HOST (GPU), UNCLEAN labelled |
| Alternative architectures | Do Mamba2 or text-diffusion students raise committed tokens per weight pass enough to matter on a bandwidth-bound machine? | ANALYTIC to HOST screens |
| Simulator (Tick) | How well does Tick predict unseen PHYS cases, and which hazard and bus terms does it still miss? | SIM scored against PHYS |
| Process | Is the repo navigable, are results reproducible from a manifest, and are stale statements removed? | HOST |

## 4. Ledgers and where they live

- `SPEC.md`: objective, standing gates, current owner-directed priorities.
- `docs/PLANNING_ITERATIONS.md` (this file): the loop and pillars.
- `docs/iterations/`: one file per iteration (plan and retrospective).
- `docs/PARKED.md`: parked lanes and revive triggers.
- Paperclip: the live task tree (tasks link to the iteration file); decisions needing the owner are asked once, in one place.
- Private raw captures stay under `/Volumes/NVM/Tensor64-Private`; git holds manifests, hashes, preregistrations and results.

## 5. Rules the loop enforces

- Predict before measuring; commit the prediction first; score it afterwards.
- A failed run is preserved and explained before it is retried. A host fix is not a hardware fix until a PHYS run says so.
- Labels never mix. A host-derived statement about physical data is HOST analysis of PHYS data.
- Every claim says what it does not show. A throughput number needs the timer boundary and clock calibration it was measured with.
- Training and distillation results are UNCLEAN-labelled with the residual list; the lockbox role is never trained on or scored.
- No fully resident dense model is a candidate.
- Spend the allowance on lanes that can change a decision; when the allowance is the scarce input, rank lanes by expected information per allowance unit.

## 6. Iteration 0 (2026-10-29 overnight, ends at the 18:00Z Codex cutoff)

Inputs (all as of 2026-10-29 08:50Z):

- Production Q6 multi-position kernel is wrong on hardware at M = 1/2/4/8 (A/S rows wrong 32/64/128/238-256) both before and after the vector-spacing change (PHYS captures 2026-10-28 and 2026-10-29; HOST analysis, not yet strict-verified). Root cause open.
- The 1,089-case boundary / PI-CRC matrix stopped twice on a state-compare mismatch (PHYS, no data accepted). Read-only state-stability mode not yet built.
- Strict RDRAM fit: all eight ANALYTIC matrix cells exceed 7,597,480 B; closest overall +20,976 B; closest that keeps 256-token hot KV +369,136 B, before unresolved allocations.
- Training: CE-only control (seed 1996, Lightning-16K tokenizer) prepared, not launched; no distillation result exists.
- Tick predicts shared-weight RSP work but not PI/SP/CPU overlap or hazard-dependent behavior.

Updates during the iteration (each dated; the inputs above are the 08:50Z snapshot):

- 09:04Z and 09:06Z: the Q6 activation-base fix `f901620c` passed 128/128 samples in two boots (PHYS diagnostic). The earlier "wrong at M=1/2/4/8" input is resolved; no schedule with PI, SP DMA and RSP together has run.
- 09:34Z: the read-only state-stability ROM `c1cc2d04` ran three boots (PHYS diagnostic). 4 of 1,120 compared bits move with no stores (the on-board chips' MODE current-control field and the RI_REFRESH bank bit); everything else is stable (`1baeb9ce`). The matrix stops were therefore not caused by the matrix's own stores.
- 09:25Z: the 8B teacher cache passed qualification (1,164,962 valid positions); production continues on one 4090 at about 2,450 teacher tokens per second, which is CPU-bound (GPU about 53% busy).
- 09:28Z: the CE control and the new trainer agree on 48 microbatch losses (HOST); both peak at 23.86 GB allocated on a 24,564 MiB card from the second update. The "21,504 MiB envelope" quoted in one report has no source in the recipe or repository.
- Platform limits that cost time tonight: runner sandbox (fixed by restoring native execution at 09:06Z), 12-17 skill limit, 20 cross-issue writes per run, ChatGPT Web `error` flag (board-only clear), a monitor that stored a `[redacted]` external reference and never fired.

Queue (Paperclip tasks in parentheses are the executors):

1. Q6 root cause from existing PHYS captures, then one confirmation run (SCO-131).
2. Boundary state-stability mode and preregistered analysis, then the matrix (SCO-132).
3. LFM2.5 teacher-target cache and the distillation-first student arm paired with the CE control (SCO-139, SCO-140, SCO-124).
4. Research: MoE/Engram/looped-core training, cross-tokenizer KD, Mamba2, text diffusion (SCO-141, SCO-144, SCO-142, SCO-143).
5. Tick pipeline and RSP dual-issue model with predictions scored on existing PHYS cases (SCO-145, SCO-146).
6. Repository organization proposal (SCO-147); iteration retrospective at 18:00Z.

Retrospective items to fill at the cutoff: which lanes produced decision-changing evidence, what the platform limits cost (runner sandbox, skills limit, per-run write cap), allowance used versus the 0%-by-cutoff target, and whether the Pro channel was restored.
