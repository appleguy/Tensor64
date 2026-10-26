# Three Luna Max lanes for Tensor64, and ChatGPT Web as the senior-review channel (PROPOSAL, t64-codesign, 2026-10-25 11:2x PM PDT)

Status: a plan only. Nothing is launched, no task file is written, no ChatGPT message is sent. The owner pause stands until the owner answers the selector in section 6.

## 1. What the owner asked (exact, mid-turn, about 11:15 PM PDT)

1. "We have codex budget but need to stay slow on Claude. Are there 2 or 3 lanes for Tensor64 that we could launch productively under Luna Max? They could use the console, etc. come back to me with ideas on how to structure it."
2. "How good were the ChatGPT Web Extra High dispatches that you did? It would be a good channel for Luna Max to get more senior oversight or coding too."

## 2. Facts that fix the structure (all re-checked tonight)

- The physical console is one device behind one lock (`scripts/sc64_lock.py`): physical jobs run one at a time, never interleaved. So only one lane touches the console; the other lanes feed it (predictions, ROM builds, analysis) and read its results.
- Owner rules in force for Codex: Luna only, no Sol on Tensor64 (10-24), up to four Luna workers at once, Luna max for long hard work and xhigh for ordinary coding or review, every task logged with model, effort and outcome in `zagent/ops/fleet/model_fit.json`, never busywork (`zagent/docs/research/codex-pro-reset-plan-20261024.md`).
- Claude stays slow: this lane (Sonnet) only writes task files, checks results and grades them. No Claude worker without the owner's approval.
- The canonical Tensor64 checkout is shared, ahead of origin and dirty with foreign files, so every lane works in its own leased worktree (`wt.py new`), commits by pathspec, and lands with `wt.py integrate`.
- A worker told nothing about its receipt skips it (3.5 h lost once): every task file must say the herdr receipt to the Lead is authorized.
- Console rules (skill z-agent-tensor64-hil): SC64 lock around every operation, strict verifier, crash-recovery entry in every ROM, park ROM on exit, no tracked edits while the lock is held, equal-length output paths for paired ROMs. A physical reset of the console is the one thing a worker asks the owner for; it stops and mails the Lead.
- What is open on the console today: the third and fourth FFN widths (1024 and 1088) that decide whether a CPU-stage break below 1152 explains the 960 miss of 8.90 ms (7.2 percent); the 13.8 microsecond per 4 KiB fast-PI overhead whose origin is open; three RSP probe arms that failed twice (low priority). The ChatGPT Extra High answer on the CPU bend adds probes that need one builder change (a data-pad flag).

## 3. The three lanes

| lane | model | touches | job | finish line (checkable) |
|---|---|---|---|---|
| 1 Console runner | Luna max | console, under the lock | owns the physical queue. Job 1: build FFN 1024 and 1088 with `--ffn` on equal-length paths, run control, 1024, 1088, 1088, 1024, control under the lock and the strict verifier. Next in its queue: the data-pad probes from the Extra High answer once lane 2 adds the flag; the 13.8 microsecond overhead origin. | refuses to build until lane 2's prediction commit exists (it checks git log); strict verifier pass on every run; raw outputs saved; result note with the measured stage table; failed or surprising runs kept |
| 2 Predictor and fitter | Luna max | CPU only (Tick, builder, tests) | writes and commits the prediction (smooth and step models plus a per-stage CPU residual rule) before any ROM exists, adds the builder data-pad flag with a test, then after lane 1's note lands rebuilds Tick CPU stage costs from the measured table and scores the residual against held-out widths | prediction commit time earlier than the first ROM upload; Tick tests pass; a scored residual table; no tuning to one workload |
| 3 Reviewer and freeze packet | Luna xhigh (review class); max only if the owner prefers | CPU only, reads | blind adversarial review of the unfrozen pre-registrations (knowledge-distillation draft v3, instruction-mix amendment 4, eval strategy) and of lane 1 and lane 2 notes before they are trusted; assembles the owner-question packet for the exact teacher screen and data; reruns the containment scan when the frozen shard manifest arrives | every finding has a file and line and a failing check or a recompute; nothing edited in the documents it reviews |

The split between lanes 1 and 2 is the point: the predictor never sees a console number for a job until it has committed its prediction, and the runner never designs the prediction. That is the repository's prediction-before-observation rule enforced by who holds which file, not by trust.

Common rules for all three: leased worktree, pathspec commits, one concise mail to this lane per finished job, stop after two identical failures, no GPU, no WRX ssh, no cloud, no model loads on the Mac, no ChatGPT send from a worker (section 4). This lane grades each task and writes the row to model_fit.json. A fourth Luna worker is allowed by the owner's cap but nothing in the open work needs one today; the physical queue, not the worker count, is the limit.

Not proposed as lanes: model training and scoring (need a GPU admitted by wrx-lead), anything on the Mac that loads a model (mac-lead holds that slot), ChatGPT work (owner cap and pause).

## 4. ChatGPT Web Extra High as the senior channel: how good it was

Evidence: the three prompts sent tonight at GPT-6 Extra High (disposition note `2026-10-25_astra_pro_disposition_v1.md`, written after re-reading every cited fact) and the seventeen earlier long-report threads (`2026-10-25_chatgpt_queue_c_disposition_v1.md`).

What it did well:
- Three prompts, 3 of 3 messages, 0 of 2 follow-ups, answers 15 to 27 minutes after sending. No wrong number or source claim found in any of the three on my re-read: the statistics values (chi-square based factors, sign-flip floors), the multiply-accumulate and parameter counts of every architecture candidate, tier gaps and GPU-hour formulas all reproduced in python.
- It found real issues: the draft's practical-importance bar scales with seed noise, which it argued should not (a genuine conflict with my draft, not yet decided); the knowledge-distillation term should be called a projected-target surrogate until common-event semantics are shown; add a mask-rate audit, a learning-rate overlay and exact cache identity to the drill. It ranked a mechanism list for the CPU cost bend (cache set conflicts first) with six probes and its own strongest counter-datum.
- Delivered scripts and tables that reran byte-identical (toy gradient script, held-out fit script), and in the long-report threads most cited numbers reproduced.

Where it was weak (so any use needs these guards):
- It only knows what the prompt contains. Zd uploads no attachments. Tonight's miss: it priced a mixture-of-experts slot on a 369,424 B headroom, but the only physical build of that family is 555,256 B over the strict tier; I had not told it. Wrong by omission, mine, but it is how this channel fails.
- Its mechanism claim about the CPU bend is a ranked guess until the console runs the probes; graded by the probes, not by how it reads.
- Earlier threads had defects the re-read caught: a first turn far short of the ask, a wrong payload schema, a summary line that contradicted its own table (8 confirmed against 7 in the table), a recommended window that would break the 256-token context cap. External citations were mostly unfetched.
- Caps: 20 new threads a day (override only by the owner), two threads at once, nine turns each, and every result is a proposal that needs a re-read by someone (not timed tonight; the 105-line and 21 KB answers each took a full pass against the repository, and the long-report threads took far more). No head-to-head against Luna max on the same input exists; I would not claim it is better than Luna, only different (fresh independent reader, strong on statistics and written reasoning).

## 5. How Luna Max would use it (escalation ticket)

1. A lane hits a decision with two or more live options, a statistics question before a freeze, or a mechanism it cannot explain after its own measurements. It writes a self-contained pack of at most 30 KB: the question, the tables, what is already measured or already built (to avoid wrong-by-omission), the constraints, and the exact answer format wanted.
2. The pack goes to this lane (or whoever the owner names) for the send; workers do not send. Only with the owner's go for the day, because of the pause and the cap. Limit per ticket: one message plus at most one follow-up at GPT-6 Extra High.
3. The answer comes back as a file. A Luna xhigh reviewer re-reads it with a verified, wrong or unverifiable table, as in the disposition note, before any lane acts on it. Code from ChatGPT is run and tested by Luna before it is accepted.
4. Outcome and cost are logged (thread, effort, minutes to re-read, accepted or rejected) so the channel is judged by results after about ten tickets, not by impression.
5. Good first tickets: the CPU-bend mechanism after lane 1's widths land and if the residual stays unexplained; the practical-importance bar versus seed noise before the distillation freeze. Not for: console operation, routine coding from a written spec (Luna does that), anything needing the repository.

## 6. Owner decisions asked (selector; defaults stated)

1. Which lanes to launch (default: all three).
2. Whether this lifts the pause for these three lanes only (default: yes for these lanes, pause otherwise unchanged; without a yes nothing starts).
3. Effort (default: max for the console runner and the predictor, xhigh for the reviewer).
4. ChatGPT escalation channel (default: plan only, no sends, until the owner gives a go for a first ticket).

## 7. Owner answers (11:2x PM PDT, exact in the exact-asks file as O21)

All three lanes, pause lifted for these lanes only, effort max / max / xhigh, and the ChatGPT channel offered to the two max lanes for up to 3 uses each before 9:00 AM PDT on 2026-10-26 (typed answer, so it lapses at 9:00 AM unless the owner extends it). Interpretation recorded: one use = one message (a follow-up counts), this lane sends, workers do not; the daily cap of 20 new threads still applies (queue C files 18 to 20 take 3 at 00:00).
