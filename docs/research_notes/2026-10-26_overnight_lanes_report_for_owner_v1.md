title: Tensor64 overnight lanes report, October 26
summary: Clean console results at widths 1344, 1024 and 1088, a refit CPU stage model, a stalled memory-timing sprint, a Neural Composer prototype, your four teacher-screen answers recorded, and two infrastructure faults found.

# Overnight lanes report for the owner, October 26

Written at 8:01 AM PDT, after the 8:00 AM check-in; refreshed at 8:11 AM PDT to record your four teacher-screen answers (given at about 8:06 AM). Four Luna lanes have run since about 11:30 PM: the console runner, the predictor and fitter, the reviewer, and Neural Composer. Nothing here froze a trial, started a GPU run, or touched WRX80, the cloud or a Mac model load.

## In one paragraph

The physical console measurements for the wider feed-forward layers came back clean and inside every registered band. The simulator's per-stage CPU model did not match them as first registered, and the predictor refit it and wrote down a new prediction before any ROM was built. The memory-timing sprint has not produced a read yet: its first read-only upload timed out, so nothing was written to RDRAM. Neural Composer has a playable prototype and a small trained model. Your four teacher-screen answers are recorded (below); nothing is frozen yet. Two infrastructure faults were found and handled: the 4-hour lanes digest had silently failed, and the Mac boot disk had filled up.

## What each lane produced

**Console runner** (running now)
- Six strict-pass console captures at feed-forward widths 1344, 1024 and 1088. Steady-state time per token: 821.280, 710.911 and 737.328 ms, all inside the registered bands. Result note commit `79b574df`.
- The registered cache-threshold explanation did not hold: the per-stage CPU residuals fit neither the smooth model nor the 4 KiB step model that was registered.
- The 1344 build's physical memory high-water mark is 8,126,704 B, which is 529,224 B over the strict memory tier. The 1024 and 1088 builds are under it.
- Layout contrast at width 960 (4096 B gap versus 8192 B gap): repeat 1 of both passed strict verification. Repeat 2 of each is queued or capturing. The result note comes after those.
- Memory-timing sprint: plan committed before any ROM. The first read-only inventory upload timed out after 570.5 s with no output, zero writes, and the console was parked and not reset. An extra diagnostic build is ready and not yet uploaded. No timing field will be written until the read-only inventory works.

**Predictor and fitter**
- Found that the registered smooth and step endpoint values were CPU-busy residuals, not sums of the ten stage residuals. Refit all 14 CPU stages and checked on widths 960 and 1152: sum error +0.219 ms at 960 and -1.709 ms at 1152.
- Built the data-cache event diagnostic (only 128 of 512 colour phases are 64-byte aligned, a catch from the reviewer). It counts events and fits no per-miss cost yet.
- Registered a width-1216 prediction before any ROM: 781.351 ms per token, sensitivity range 749.884 to 812.819 ms. That range is not a confidence interval and the width is outside the measured domain.
- Surveyed Ares, CEN64 and MAME as a base for the planned pipeline simulator and ran an Ares control-flow trial. It has not written a recommendation yet.
- It sat blocked waiting for the runner's layout note and re-audited its own work. I told it to score the repeat-1 layout captures now (marked provisional) and stop re-auditing.

**Reviewer** (finished)
- Independently recomputed the runner and predictor results. The raw stage values reproduce within 3.4e-10 ms.
- Refreshed the teacher-screen freeze packet. Nothing is frozen and nothing was sent anywhere. It lists four choices for you.

**Neural Composer** (finished)
- Seven product directions written up and an eight-note browser jam prototype (click or keyboard input, three model continuations, branch selection, chip-style audio).
- A CPU-trained small model on retro MIDI: 95,124 parameters, 32 training and 16 validation songs, validation loss 1.2215 (perplexity 3.39). Private and local only, per your fair-use note.
- A numeric version of the model for the console is built and matched Ares on four vectors and 740 RSP tiles with zero mismatches. The physical run waits for the runner.

ChatGPT Extra High: none of the six allowed uses were spent. The permission lapses at 9:00 AM today.

## Your four teacher-screen answers (about 8:06 AM PDT)

You chose the Recommended option on all four. They are recorded as your decisions and passed to the reviewer for the freeze packet (`/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes/reviewer/out/freeze_packet.md`). Nothing is frozen.

1. Teachers: keep Qwen and Nemotron; Gemma is added only after its base lineage is verified; the shortlist stays open.
2. Test panels: the 499-item first stage plus the full 2,499-item second stage, with the 2,420 unflagged items reported beside it.
3. Student training data: the existing recipe, but only after its exact shard list exists and the 178 overlaps with locked evaluation data are resolved.
4. Minimum practical gain: fixed at 0.010 bits per byte, with a separate noise and power statement.

The freeze stays gated on three things: the item-level disjointness receipt, resolving the 178 overlaps, and the exact shard list. Every Qwen score row is still marked unclean until the receipt exists and the overlaps are resolved. No knowledge-distillation cache or student run starts before then.

## Problems found

- The 4-hour lanes digest at 4:00 AM never arrived. The mail system rejected it because the lane check-ins carried older time stamps. Fixed in the collector; the 8:00 AM digest went through.
- The Mac boot disk was at 100% full (100 MiB free) from about 427 GB of leftover Xcode Instruments profiling data, which broke shell scratch files for a while. I deleted nothing and mailed mac-lead and fleet-operator. By 8:00 AM it showed 413 GiB free, so someone cleared it; I do not know who.
- Predictor and reviewer spent turns re-auditing finished work. Both goals were or are being narrowed so they end.
- Spend note: the overnight work used Luna lanes and CPU only.

## Next

- Runner: finish the layout repeats, write the layout result note, then retry the read-only memory inventory.
- Predictor: score layout repeat 1, then repeats 2, then a held-out check.
- Me: park until the next digest. The reviewer folds your four answers into the freeze packet as your decisions. No GPU, WRX80 or model work starts without your word.
