# Goals for the three Luna lanes (DRAFT for owner steering, t64-codesign, 2026-10-25 11:3x PM PDT)

Status: drafts. Nothing is launched. Written to the fleet goal rules (`zagent/docs/research/agent-goal-setting/best-practices.md`, owner limit 2000 characters): one result the lane's own actions can finish, at most three proofs the transcript can show, no clock times, anything gated by another lane or an owner reply kept out of the proofs and named in one "while gated" sentence, the plan and dates in the cursor. Owner answers that fix the setup: all three lanes, pause lifted for these lanes only, effort max / max / xhigh, ChatGPT Extra High 3 uses each for the two max lanes before 9:00 AM PDT 2026-10-26 (exact words: exact-asks file O21).

## Why these outcomes and not "run the two widths"

The measurement is a means. What the owner needs is a simulator that can be trusted on architectures that were never built. The 960-wide test missed Tick's prediction by 8.90 ms (7.2 percent), on the CPU side; the open question is whether that is a real step in the machine (a cache effect) or a modelling slip. So lane 1's outcome is the answer to that question from the real console, lane 2's is a prediction that can be wrong in a recorded way and is then corrected without fitting one workload, and lane 3's is what the owner needs in hand before approving any GPU spend on the distillation trial. The dependencies between lanes (prediction before ROM, results before refit) go in the "while gated" sentence, not in the proofs, because a proof that waits on another agent stalls the stop check.

## Lane 1: console runner (Luna max)

Outcome: find out from the real console whether the CPU cost of the feed-forward step drops faster below width 1152 than Tick predicts, by measuring widths 1024 and 1088 against the control, then keep going down your queue one probe at a time.
Proof, shown in the transcript: (1) for every run the strict verifier output and the measured stage table; (2) a committed result note that puts each width in the row the predictor registered beforehand, with raw outputs and their hashes kept, including any failed or surprising run; (3) the console parked and the lock released.
Constraints: build a ROM only for a measurement whose prediction is already committed to main (check git log, with its commit time before the first upload); equal-length output paths for paired ROMs; the SC64 lock and the strict verifier on every operation; no tracked edits while the lock is held; ask the owner only for a physical reset; stop after two identical failures or any result outside the registered interval, and report.
While the predictor's next commit gates you: prepare the builds and the run script and review the queue; never end a turn with work available.

## Lane 2: predictor and fitter (Luna max, CPU only)

Outcome: make Tick's CPU-stage prediction falsifiable first, then correct it only where the console proves it wrong.
Proof: (1) before any ROM for widths 1024 and 1088 exists, a committed note on main with the smooth and step predictions, the per-stage rule, and a table of outcomes saying what each result would mean; (2) the builder data-pad flag with a test, and, once the runner's result note lands, a scored residual table for both widths with Tick's CPU stage costs rebuilt from the measured table and checked on a width the fit did not see; (3) Tick's tests pass and the whole table is reported, not only the part that fits.
Constraints: CPU only (no console, GPU, WRX ssh or Mac model load); never read a console number for a job before its prediction is committed; Tick is the only simulator refined and the analytical one stays frozen; do not tune to one workload; every number carries its label (physical, simulated, projected).
While the runner gates proof 2: write the next job's prediction (the extra probes) and its tests.

## Lane 3: reviewer and freeze packet (Luna xhigh, CPU only)

Outcome: the owner can approve or reject the exact teacher screen and training data for the distillation trial knowing every defect already found.
Proof: (1) a findings table for the unfrozen drafts (distillation draft v3, instruction-mix amendment 4, eval strategy), each row with file and line and a failing check or a recompute; (2) a settled answer, by simulation of both rules' error rates under stated noise, on whether the practical-importance bar should scale with seed noise (our draft says yes, the ChatGPT Extra High audit says no); (3) a selector-ready packet of the owner questions with defaults and consequences.
Constraints: read-only on the documents (proposed patches go in separate files); CPU only; a finding with no check behind it is marked unverifiable; nothing frozen, nothing sent to a GPU lane.
While gated on the other lanes or the frozen shard manifest: review each of their notes blind as it lands; rerun the containment scan when the manifest arrives.

## Cross-lane mechanics (not in the goals)

- Handshake by git, not mail: the predictor lands the prediction on main (leased worktree, `wt.py integrate`); the runner checks `git log origin/main` and refuses to build without it. Results note the same way, back to the predictor.
- Every lane mails this lane one short note per finished job; this lane grades it into `model_fit.json` (model, effort, outcome, the mistake if any) and tells the owner in plain words.
- ChatGPT uses (max lanes only, 3 each, this lane sends): packs written by the lane, at most 30 KB, one message per use, answers re-read by a Luna xhigh pass before anyone acts.
