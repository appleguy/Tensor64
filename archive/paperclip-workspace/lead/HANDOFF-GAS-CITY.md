# Tensor64 lead — Gas City Studio orientation and handoff checkpoint

Written 2026-11-21T04:49Z (2026-11-20 20:49 PST) by Gas City session gcwhs2-372
(`tensor64-lead`, Studio DeepSeek V4.1 Flash, OpenCode v2 agent profile `qwen`).
This is a fresh context, not a continuation of Claude `tensor64-lead` (tensor64-10 /
zagent-3, which is paused and must not be resumed). No training, beads, services,
files under Tensor64 project paths, or Claude sessions were touched.

## What this session can and cannot do
- Read-only orientation is what it was created for (Studio lane, 131,072-token
  server context; no 256K and no priority admission is implemented).
- CORRECTION 2026-11-21T04:52Z: the earlier denial is stale. Owner authorized full tool
  and filesystem access for all OpenCode lanes and it is live in this session with no
  restart. Verified with the NATIVE write tool: created
  `Tensor64/.owner-permission-test-tensor64-lead` ("permission-test"), read it back
  identical, then removed it (shell `rm`); `git status --porcelain` empty, branch `main`.
  So this lane CAN write under `/Volumes/NVM/AI_Coding_Projects/Tensor64` now.
- Still unverified after the fix: whether `cd /Volumes/NVM/Beads` and other external
  directory reads are allowed, and whether the `bd` circuit breaker is still open.

## Live program state (verified 2026-11-21T04:45-04:49Z, read-only)

### Priority frame has changed since the last Tensor64 cursor
The current fleet goal (`workspaces/lead/beads-pause-20261121/LEAD-CURRENT-GOAL.md`,
`workspaces/lead/PAUSED-LANES-PRIORITY-20261120.md`, `fleet-incident-review-20261120/CHECKPOINT-LEAD.md`)
puts Tensor64 at item 3 and narrowed: "Preserve Flux Tensor64 training on its excluded
3090, verify progress, checkpoint integrity and graceful stop." Multica/Gas City
fleet work is item 1. Tensor64 is not the top program this cycle.

### D640 fresh training run COMPLETE (the main factual update)
Host `flux` (ssh tech@flux), run dir `/home/tech/t64/fresh/run2`:
- `[+] Training complete: 3,014,656,000 tokens` at 2026-11-20 19:14:07 PST; final step 23,000.
- `final.pt` 3,732,615,833 B, mtime 19:14; `latest.pt` 11.17 GB; only 3 `ckpt_step_*` retained.
- Final val NLL: fineweb 2.874, tinystories 1.5832, instruct 2.9233, facts 2.3359, factmc 2.6715.
- QAT was on for the tail (qat=true from ~step 22,650; 0 clamped tiles), loss ~2.4-2.8, tok/s ~41-42k.
- No training process running; 3090 shows 0 MiB / 4%. The 3070 carries `flux-qwen`
  (`systemctl --user is-active flux-qwen` = active, 7,224 MiB, 73%) — leave it alone.
- `run1` is NOT the live run: it holds a `PAUSED` file at step 11,741 / 1.539B tokens (11-19 22:14) and is
  superseded by run2. Prior lead note "training was NOT running" matches run2 completing; verified directly.
- Held-out sample panels exist only to s12000 (`panels_heldout/run2_s6000*`, `run2_s12000*`);
  no final/late panel was found. Checkpoint integrity beyond `final.pt` size/mtime was not re-hashed.

### Beads (the only work ledger) is currently unreadable
- `bd` resolves to `/Volumes/NVM/AI_Ops/bin/bd`, project `/Volumes/NVM/Beads`, database `b`,
  configured port 49676 (`.beads/metadata.json`), but no dolt-server.port file and no listener
  on 49676. Client fails: `dolt circuit breaker is open: server appears down`.
- Last dolt-server.log writes ~2026-11-20 16:05 PST (serialization-failure warnings only, no clean stop line).
  Last backup 17:44 PST. A separate dolt on 127.0.0.1:57150 belongs to the gas-city workspace, not Beads.
- Consequence: `t-train`, `t-demo` and all slice status (e.g. `b-5fbif.*` falcon items) could not be read
  this wake. The fleet lead already recorded this as "unavailable/circuit-breaker, not proof of whole fleet
  database failure". Restarting `bd dolt` is a service action — operator/lead decision, not taken here.

### Repository (canonical main) is healthy and far ahead of the last cursor
`/Volumes/NVM/AI_Coding_Projects/Tensor64`, branch `main`, clean, 2,874 commits since 2026-11-07.
Latest work is D640/corpus/quant, not the Nov-7 t-demo/t-train framing:
- corpus option B + slot assembly (`e5e7dfe96`, `b29ac329c`), length ladder/`--extend-seq-len-on-resume` (`27986790a`, `030841f23`);
- sealed blind on-topic eval protocol + factual-likelihood eval (`13e24d733`, `d7f28097c`, `adb5793cf`);
- falcon w8 console scheduling (pump/revert series), falcon quant recipes (`949755b63`, `01c3a6d18`).
`docs/CURRENT_PROGRAM_STATUS.md` is explicitly historical and points to Beads; do not use it as state.
Recent research notes (Nov 20): `docs/research_notes/2026-11-20_falcon_advanced_quant_plan.md`,
`..._falcon_w8_rdram_budget.md`, `2026-11-20_coherence_plan_of_record.md` (owner's definition of success:
"plausible, clear, ideally on-topic text"), `2026-11-20_corpus_options.md`, `2026-11-20_blind_eval_protocol.md`.

### Corpus and training plan of record (read: coherence_plan_of_record + fresh-run MANIFEST)
- Corpus 6.67B tokens, English-only/no-code/no-math, 8K tokenizer (BOS 0/EOS 1) — note SPEC.md still
  states 16K as tokenizer of record; the fresh D640 run used the frozen 8K. That divergence is an open
  contract question, not something this session may resolve.
- Long-document ladder (512 -> 1024 -> 2048) with document masking and a late 128-token sliding-window
  console-matched stage is the plan; only 512 was executed in run2.

### N64 / physical side
- `sc64-proxy` (PID 88715) has been up ~1d12h and listens on 127.0.0.1:19596; `sc64_session` park at
  `Tensor64-Private/working/sc64_park/current.z64` sha256 `1090c17bad10a008…` (2026-11-18).
- Console runner `lanes/t64-console-runner` is idle with an empty queue (RESULT 2026-11-20 11:57), last
  receipts 2026-11-20T1901Z falcon-sched1 PARITY 32/32. No Lead-held SC64 admission observed.
- t-demo history from the old cursor still stands: L110 5x128 at 2.09 tok/s, bit-exact with the Engram table,
  text incoherent; that is unrelated to the new D640 run.

### Falcon quant lane (paused by owner stand-down, artifacts intact)
`lanes/t64-falcon-quant-recipes/HANDOFF-20261120.md`: sensitivity sweep and mixes done; 4 mixes priced from
the real packer (mixA 4.850 bpw / mixC 6.105 / mixD 4.998; w8 95,966,336 B; W5s 59,336,576 B); mac=exact
KL so far w8 0.0020, mixC 0.0272, mixA 0.129, mixD 0.125; mixB/w5s/w4s interrupted (SIGTERM at 16:11 PST,
per-arm JSONs intact). No RESULT.md yet; no Beads claimed by that lane.

## Next safe actions (ranked; none resume training or claim work)
1. **Operator decision: restore/confirm the Beads dolt server**, or confirm Beads is intentionally paused
   during the Multica/Gas City pilot. Until then no bead can be read or written, so no slice can be
   legitimately claimed. This is the single blocking unknown for Tensor64 work.
2. **Evaluate the completed D640 run2 `final.pt` read-only on flux** (CPU or idle 3090, explicitly authorized
   first): owner's coherence test is sample-based (`sample_checkpoint_panel.py`, 20 story openings + 20
   prose/web prompts, 300 tokens) plus blind side-by-side. Nothing at final exists yet; the last panel is
   s12000. This is the cheapest real signal on whether the new corpus/recipe worked.
3. **Record run2's completion in the durable record** (Beads comment on the training item, or the lead
   checkpoint file) once Beads is readable: token count, step, final NLLs, artifact paths, and the fact
   that training is finished rather than stopped.
4. **Resolve the tokenizer-of-record divergence** (SPEC 16K vs D640 8K artifacts) before any export/N64
   acceptance claim; it changes ROM size, Engram table and eval bindings.
5. **Falcon quant lane**: finish mixB/w5s/w4s arms then blind sheets — CPU-only, ~43 min/arm, resume commands
   are verbatim in that lane's HANDOFF. Only if the owner wants N64-side quant progress ahead of D640 eval.
6. **Do not** restart training, start the 1024/2048 ladder, run DFU/console captures, or touch flux-qwen,
   until items 1-2 give evidence and the owner/lead authorizes compute.

## Unknowns / caveats
- Beads contents (t-train, t-demo, b-5fbif slices) unknown this wake; no status claims made from memory.
- Whether the Beads outage is planned (Multica migration) or accidental — unresolved.
- `final.pt` integrity is asserted from size/mtime only; no hash comparison against a manifest was done.
- Real context limit of this lane is 131,072 on the server; the requested 256K and preemptive priority
  are unimplemented (ingress returns 429 busy, not a queue).
- Write scope: Tensor64 project paths are now ALLOWED and verified (see correction above).

## Restart reads (in order)
1. This file.
2. `/Volumes/NVM/AI_Agent_Runtime/workspaces/lead/beads-pause-20261121/LEAD-CURRENT-GOAL.md` (item 3 = Tensor64).
3. `Tensor64/docs/research_notes/2026-11-20_coherence_plan_of_record.md` (owner intent + ladder).
4. `Tensor64-Private/working/fresh-run-20261119/MANIFEST.md` (corpus actually shipped).
5. Live: `ssh tech@flux` run2 log tail + `bd show t-train` only after Beads is readable.
Do not reload `CURSOR.md` wholesale — it is the Nov-7 Paperclip-era index and is now misleading
without the Beads reads it depends on.

Next-difficulty: 2.0 (restore Beads read path, then one bounded read-only eval of final.pt; no repo edits needed).
