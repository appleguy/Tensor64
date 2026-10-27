HISTORICAL, archived here read-only on 2026-10-27; not rules. The owner-rule tags and the queue rows are the record; nothing below is a live ask or a numbered list to follow.

# Old owner asks: where each one ended up (2026-10-27)

One line per row of the frozen file `docs/research_notes/archive-historical-2026-10-27/2026-10-25_codesign_owner_asks_exact_v1.md` that was not marked done. Rows are named by what was asked, not by number. This answers advisor-requirements-review row qitem-20261027190135-246c4f740b404464. "Covered" points to a live qitem, mission or slice, or a CRAFT line; "dropped" gives the reason. Most of the older rows belonged to the stopped t64-codesign seat, replaced by the clean rebuild (rig t64) and then by the Lightning teacher selection.

## Teacher choice and logits (all before the Lightning selection)
- Compare logit-saving speed on the 4090 and the 3090 for the top trainers: dropped, the teacher is now Lightning Base; the speed question lives on as the quantization frontier (qitem-20261027185927-1457f79af4845a2d). The 3090 needs a GLM-offline window from the owner, still an open decision in the cursor.
- Can Qwen 35B fit but not Nemotron 30B, and try a 500 MB spare instead of 1.5 GB: covered by the 4090 fit rule in the plan note `docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md` (keep 1.5 GiB spare) and by the quantization ask 1457f79a.
- Look into the Super VL 120B NVFP4 teacher and download it and its base: dropped, superseded by the owner's Lightning selection. Its downloaded files stay where they are; deleting them is a separate owner-approved cleanup, not an ask.
- Use only the base for teacher tests; move the instruction-tuned model to the Mac: dropped, superseded by the Lightning Base selection (Qwen is out).
- NeMo Gym and the FP8 Dory model as a teacher: dropped, the Dory proxy served only the tokenizer experiments; note `docs/research_notes/2026-10-27_dory_mxfp8_teacher_and_nemo_gym_note_v1.md` keeps the result.
- Build the model around matching the Lightning teacher with a 16K tokenizer, quant on both GPUs, start collecting trainer logits: covered by qitems 1457f79a (quantization and speed) and de27ea4c6fe5d1a9 (tokenizer match, then adaptation), mission lightning-teacher-match slices 01 and 02, plus the plan note.

## ChatGPT Web dispatch
- Answer the five waiting threads, file the next batch as the cap allows: dropped, four threads were closed and consumed in 10-25; nothing is left to answer.
- Plan Pro-level dispatch with three prompts: covered by qitem-20261027181327-de8f162ee2b7fb93 (Pro and Extra High locked, waiting on the owner; retry with chatgpt-web at most 20 new threads a day).
- Offer the Extra High channel to the two Max lanes: dropped, those lanes and their 9 AM window are over with the stopped seat.

## Luna lanes, check-ins and goals
- Approve console runner, predictor and reviewer lanes at Max effort; console runner keeps going on its own reasoning; build the cache simulation now: dropped as lanes (stopped seat); the roles live on as t64-n64-runner and t64-reviewer in the new rig, and the cache-simulation work is a slice 02 matter.
- Check-in only every four hours, cleared state until they call: dropped, replaced by queue rows plus the 7200 second periodic reminder (t64-lead CRAFT "Goal and wake").
- Fix the restart-before-batched-supervisor problem and audit lane goals: dropped, no seat has a harness goal any more (owner standing rule in CRAFT "Goal and wake").
- Clear the goal for the data lane: covered by the same no-goals rule.
- Roll out the new rig, shut down the old seats, state the objective: covered, done by the rebuild; the objective is the first lines of every t64 CRAFT.md and `SPEC.md`.

## Ideas without a row, now one qitem
- Time the microcode swap cost and explore chained RSP microcode sections: now qitem-20261027190224-f3844dd4ee2e92e7.
- Aggressive RDRAM timing sprint with per-chip address separation: now qitem f3844dd4.
- VR4300 emulator as the base of the pipeline simulator: now qitem f3844dd4.
- Neural Composer lane: covered by `docs/PARKED.md` (revive trigger written there).
- Diffusion text model on the N64 and a study lane: dropped, answered in chat as not a main lane; revive only if the owner asks again.

## Console and readout
- What the old probe table is, read the display or SRAM yourself, nudge wrx-lead, shrink context: covered, answered in chat; the host-readable mailbox is now runner row qitem-20261027185907-e487619b20292807.
- Press RESET after the mailbox ROM failed (two earlier times): dropped, both superseded by the 10-27 working RESET (approval is a note on runner row qitem-20261027182104-2a808f3edc9c9505).
- Compaction: covered by advisor row qitem-20261027181933-6a277d5d9b9d07ac (done) and my CRAFT.md Continuity line.
- Report the selector that answered itself, root-cause it, and its retracted RESET answer: covered by advisor row qitem-20261027184444-8564eed0b9d4d033 (operator-agent owns the repro and fix); the retracted answer is void.

## 10-27 morning directions
- Lightning selected, best 24 GB quant, both 4090s, start with speed tests, Windows host CUDA with WSL only for a material gain, tell the owner if bigger hardware is needed: covered by qitem 1457f79a.
- t64-training as autonomous operator of the 4090s, and "you can update the CUDA environment or anything else on WRX80": covered by t64-training CRAFT.md (the grant line), `topology/rigs/wrx/CRAFT.md` and wrx-lead CRAFT.md under `/Volumes/NVM/AI_Agent_Runtime/trials/openrig-v072/openrig/topology/rigs/`.
- The 16K tokenizer match and the first adaptation steps: covered by qitem de27ea4c.
