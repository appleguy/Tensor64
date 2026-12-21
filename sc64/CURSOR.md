> **Superseded 2026-12-17 (owner): PWD0 is now the STANDARD PI read mode** (profile(0x28,0), window 0x000f0028, p2a-syn117; armed per token). PWD1 (0x000f0128) is the fallback, PWD3 (5/3/15/0, E3fix) is the old standard, 5/4/15/0 the stock reference. PWD0 in the decoder is clean (run-93: 128/128 tokens, SD on). Statements below about PWD3/PWD1 as standard, PWD0 unproven/corrupting, or 47.5 MB/s being conditional are historical. Rules: sc64/PWD0-STANDARD.md.

# tensor64-sc64 cursor (12-16, 4:25 PM PST)

Objective is the native goal. Records: RESULT.md, PWD0-TEST-PLAN.md, RECOVERY.md.

- State: PWD0 RTL sim-clean and timing-closed without the runtime switch (Diamond i16-sc64-p0c). Cart still runs E3fix. Reflash rehearsal done.
- Next: add the mode register, pattern mode, auto-clear and two counters; sim; mode 0 equivalence against E3fix; Diamond on flux; test ROMs for modes 0/1/2. In parallel, ROM-only profiling on console.
- Owner decision pending: flashing the new image. The rehearsal go did not cover it.
- Console is owned by this seat; tensor64-ml goes through it.

Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## Flash authorization (owner, direct message 12-16 4:53 PM PST)
Owner words: "I want you to proceed with the go without my approval, once it reaches your bar".
This replaces the earlier "ask owner for flash go" step for the runtime-switch PWD0 image (and any goal text that says to ask).
Bar stated to owner: (1) sim: mode 0 matches E3fix, modes 1/2 correct at PWD 0, every revert path disarms; (2) Diamond timing pass, CIC init + checksums verified; (3) fresh pre-flash backup reads as E3fix and rollback image staged.
Then flash, run the ladder in PWD0-TEST-PLAN.md, roll back to E3fix if mode 0 misbehaves.
Now: sim/p1/ holds the runtime-switch RTL (patch.py on sim/e3 base); next is lockstep + mode tests.

## State 12-16 ~5:35 PM PST
- GSR inference fixed with map `-noinferGSR` (diamond/tool-p1 sets PROP_MAP_MAPInferGSR False). p0a/p0c/p1c images have fast_hold merged into GSR: do not flash them.
- pair-p1 RTL now has registered fast_window and fast_stream (timing). tb all ok, lockstep mode 0 vs E3fix 30k transactions 0 mismatches.
- Timing: p1e 94.9 MHz, seeds 33: 98.7, 65: 94.4, 97: 88.7. Sweeping 129..289 (tool-p1s<N>, tag i16-sc64-p1e-t<N>). Flux runs one build at a time.
- Packaging verified: mac.local `gw-e4/sw/tools/update.py --mcu stock_mcu.bin --fpga <jed> --boot stock_boot.bin` (in gw-rollback/) reproduces E3fix chunks 2/3/4 exactly.
- Queued after PWD0 ladder: tensor64-ml's vector matmul microbenchmark (d=512, widths 64/128/256/512, 4-bit; ms/call and MACs/ms; relay 259124552938438656).

## State 12-16 ~6:05 PM PST
- DONE: flashed p1e-syn115 (owner go 4:53), ladder and soak passed. PWD0 0 bad in 210 MB with head re-read. Evidence: /Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/pwd0-console-20261216/RESULT.md
- Installed gateware is now p1e-syn115 (mode 0 = E3fix behavior). Rollback staged as before.
- Next for tensor64-ml, in order: (2) RSP matmul, (3) concurrency, (4) full-token trace at PWD0, (5) CPU stage times; then wider-window image (with short-burst re-latch fix + first-word fix).

## State 12-16 ~6:55 PM PST
- Installed gateware: p2a-syn117 (wide window: whole 0x1000_0000..0x13FF_FFFF fast while armed, same address as normal ROM; FASTW=NORMAL). Soaked at 0x10200000 and 0x13A00000: 0 bad after two head re-reads. Rollback: mac.local i16-sc64-mbench/before-p2.bin (= p1e), package p2_pkg.bin; older E3fix restore in gw-rollback/.
- Router on RSP done (n1-measure-20261216/RESULT.md): 109 us/call, token -60 ms, 3/128 tokens route differently with 16-bit input. Spec sent to tensor64-ml and tensor64-training-infra.
- Next, ML order: (ii) requantizing epilogue, (iii) fused SwiGLU with fixed-point sigmoid (coefficients/range/format still to send), (4) full-token PWD0 trace (needs decoder head re-read fix; image ready).
- Open: short-burst re-latch bug, first-word fix in gateware, int8 gemv RSP kernel, CPU/RSP overlap (CPU spins on RSP today).

## 7:15 PM PST update (tensor64-sc64)
PWD0 decoder patch (ladder/route/apply_pwd0.py, tree ~/T64-build/i16-sc64-route/tree0-exact, build0.sh): cold load now runs PWD0 with 40 transfers, 0 guard fixes, 0 start-head mismatches (run-16), i.e. segment-head re-read works. Then the ROM silently reboots right after the cold report, before the first token line (runs 15/16 loop). Fixes found on the way: PWD0 must be armed in the cold path too; debugf while PWD0 is armed crashes (CART irq storm), so print after disarm. Next: find the silent reboot in the first execute() (likely arm/disarm ordering or debug print at PWD0). Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## 8:10 PM PST update (tensor64-sc64)
PWD0 decoder (tree0-exact, apply_pwd0.py): one token (index 2, run-18, interrupts disabled while armed) completed in 749 ms vs ~860 at PWD3, 323 segments, 0 start-head mismatches, 0 guard fixes. Every other attempt (runs 15-20) reboots silently with no FAULT line shortly after the cold load; l1_fail now disarms PWD0 and still prints nothing, so it is a hard hang/reset, not an assertion. Tried: interrupts off while armed, 32-byte head re-reads (avoids short-burst bug). Next: find the hang (suspect re-latch right after head re-read window switch, or SP/RSP DMA overlapping a PI burst at PWD0); try arming only for long transfers, or head re-read without window switch. Also queued from ML (low): single RSP launch for k experts of a layer (8x128 vs 2x512, W4) to size N1 experts.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## 10:05 PM PST update (tensor64-sc64) - PWD0 reset cause found
Not a PI hang: bounded PI waits (run-24) never fired. A pre-crash hook (pwd0_precrash via t64_crash_recovery_set_pre_crash_hook) exposed it (run-25/26): CPU FP exception code 15 (denormal/invalid) at epc 0x80016f18 = l1_norm (decode.h:116) multiplying a float loaded from a weight word => a streamed word is corrupted at PWD0 beyond the segment head/page head re-reads (the console then auto-reboots after 8 s, which is the ~14-23 s re-entry loop). FCSR flush/mask does not suppress it (unimplemented-op trap). PWD3-timing armed mode 2 (tree0-slow, run-22) runs all 128 tokens (~960 ms), so arming/SDRAM-fast mode is fine; the fault is PWD0 data integrity inside transfers. One run (run-18) did finish a token with CRC ok (749 ms).
Next: locate corrupted words (read each segment twice, compare, log offset class: head/tail/mid/alignment), then widen the software fix (re-read tail/mid) or push the first-word/short-burst gateware fix (task prepared lanes/t-rtl-firstword.md for Muse when its lane is free).
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## 12:10 AM PST Dec 17 update (tensor64-sc64) - PWD0 data diagnostic (run-29..31, tree0-diag)
Added to the decoder cold load a per-segment check: re-read each segment at PWD3 twice (control b==c: 0 mismatches over 69 segments, so PWD3 is a stable reference), compare with the PWD0 delivery, plus one PWD0 re-read of the first 4 KiB of each segment.
Result: in all 69 segments ~99.9% of words differ between PWD0 delivery and PWD3 truth (70624 of 70656 words in the 4 KiB re-reads); two PWD0 reads of the same bytes also differ from each other (98%). First mismatch starts at byte offset 32 (just past the 32 B head re-read). Values vary run to run and often repeat every 8 B. So here PWD0 is noise, not sparse errors; the FP denormal crash is a consequence.
Open contradiction (unresolved, negative/uncertain): earlier cold loads reported guard 0 fixes and one token finished with CRC ok (749 ms), and the standalone soak is clean at PWD0. Possible: my comparison has a flaw (not excluded), or the decoder's PWD0 state differs from the soak (arming, timing word, interrupts, RSP/CPU traffic). Not yet tried: run the soak's exact config inside the decoder; check PI timing/arming registers at verify time; re-test with ladder soak at 129024 B bursts.
Parity answer: parity/CRC detects but cannot help if nearly all words are wrong; it only pays if errors are sparse (head-like). Current evidence says dense.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## 2:00 AM PST Dec 17 update (tensor64-sc64) - PWD0 in decoder: state, not data, is the difference (runs 32-39)
Positive controls today on the installed gateware: soak-w.z64 and soak-hi.z64 (62.9 MB ROM, real data at 0x13A00000) are CLEAN at PWD0 (bad_words_after_fix=0, 50 MB/s) - gateware and console are fine. The older soak.z64 (reads 0x10200000, single re-read) gives 100% bad: so not all 'soak-like' ROMs are clean.
Inside the decoder (tree0-diag, run-33..39), 64/512/4096-byte PWD0 reads vs PWD3 reference are ~100% wrong at every alignment, at soak-hi's own address 0x13A00000, armed (SC64 reg 0x1fff0040 reads 5b02001f, PI regs read back 5,3 under slow window), re-armed every 1 s and before the probe, with VI disabled; slow-vs-slow control 0 diffs. So not: arm expiry, address, alignment, length, VI, head fix, cache of the buffer used for the control.
Untested differences vs the soak: libdragon dma_read_raw_async path vs raw PI regs; cached vs uncached destination; sc64aux interrupts/IRQ handshake or USB polling activity; RSP/other state at boot; 'lead' bug (short burst then relatch) triggered by the preceding transfer type; DMA dest alignment (16 vs uncached 8).
Next (cheap, ordered): (1) in the decoder's matrix replace dma_read_raw_async with the soak's raw dma() on an uncached buffer; (2) run the soak's loop verbatim inside the decoder binary before decoding; (3) if still bad, remove sc64aux_init/poll. Tools: apply_pwd0.py pwd0_matrix(), runs ~4 min each. Per ML's 2 h limit I am now switching to the requantizing-epilogue prototype and will delegate test writing/log analysis to local lanes.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## ~2:30 AM PST Dec 17 — PWD0 decoder bisect (runs 42-48), cause NOT found; switching to requantizing epilogue
- Soak's exact routine (raw regs, PWD4 reference, uncached dest, 2x PWD3 head re-read) embedded in the decoder ROM at position 1 (run-42/43): lat 40..128 at PWD0, PWD1, PWD2 all ~100% bad words (65408/65536); PWD3 clean. Same routine in soak-hi.z64 via the same coldrun.py (run-46) = 0 bad words. So not the routine, not the loader.
- Ruled out (run-46..48): loader (coldrun), ROM size (soak-hi padded to 66,945,024 B with random data = clean, run-47), ROM header (identical PI timing bytes), destination RDRAM region (static buffer in low RDRAM also 100% bad, run-48), malloc_uncached vs static.
- Pattern at PWD0 (run-45 `LDEC,SKD`): delivered halfwords are the truth stream with stale repeats and drops (truth a75d d8b4 a8b8 7647 849a 6889 63a4 8789 -> got a75d d8b4 a8b8 849a 849a 6889 6889 63a4 63a4 63a4 8789 8789...); some single-bit flips (a8b8 vs a8b0) that vary between identical reads. Looks like marginal sampling/phase, not random noise. Parity would not fix it.
- Remaining differences between decoder ROM and soak ROM: code/data content of the first 512 KB (libdragon build, boot/crt), program running from RDRAM before main, ROM payload at the soak address (decoder data is real int8 weights, 192 distinct byte values; soak-hi random). Untested: data-dependence of the pattern (put decoder payload at the soak ROM's offset) and decoder-startup state.
- Decision: per ML's 2 h limit, stop PWD0 root-cause; PWD3 stays the working mode. Next: requantizing epilogue prototype.
Author: tensor64-sc64 (Claude Sonnet 5.5), session c9aede5f-72a2-4fc5-a9f4-a59d4fa65679, task tensor64.i16-sc64-seat

## ~2:45 AM PST Dec 17
Dispatched ds4 max lane tensor64.sc64.epilogue-design (ses_d7c811a4effeXQ5t6yg9GFjF9P, brief lanes/t-epilogue.md, outputs lanes/epilogue/). Console prototype follows when its REPORT.md arrives; I verify on RSP/console myself.
- ML 2:38 AM: epilogue-design lane must save and stop by 4:45 AM PST (DS4 pause at 5); continue on qwen4 xhigh in the same session if unfinished. N1 estimates omitted dense stem/coda streaming (2,014,464 B/token, ~88 ms at 22.9 MB/s); ML re-timing.
- 4:51 AM: epilogue lane files so far: lanes/epilogue/{rsp_l1w4_requant.S (4:39), ref_epilogue.py (4:45)}; no REPORT.md yet. Save-and-stop request sent via oc-dispatch (epilogue-stop-1, queued). Not yet assembled or checked by me. Resume on qwen4 xhigh in same session ses_d7c811a4effeXQ5t6yg9GFjF9P.
- 5:00 AM: epilogue REPORT.md (ds4, lanes/epilogue/) read: mode-1 int16 requant, ref model bit-exact vs closed form (4036 trials), max 1 LSB vs CPU join+quantize on 64x512/512x512/768x512; assembles (2664 B IMEM); ~106 cycles per 8 outputs padded (~115 us per 512x512 launch, ~9% of RSP time), floor ~42 us. NOT run on RSP. Mode 2 (folded operand) spec only. qwen4 verify lane tensor64.sc64.epilogue-verify running. Next: console prototype via mbench mode-1.

## ~5:25 AM PST Dec 17 — requantizing epilogue RUN ON CONSOLE (RSP): bit-exact
- ladder/ebench/{ebench.c,Makefile,rsp_l1w4r.S}; build at mac.local ~/T64-build/i16-sc64-ebench; runs run-1 (bug) and run-2 (fixed). ROM-only, PWD3 untouched.
- ds4 kernel bug found on hardware: epilogue's `vlt $v20` clobbered the v20 constants (0x7800 mask etc.) so every stripe after the first was wrong (rows 32+ all bad, row 0-31 right). Fix: re-initialise v20.e0/e1/e2, v29, v31, v30, VCO at .Lnext (+64 B IMEM, 2728 B total). The numpy model could not catch it (it models one stripe).
- After fix: 0 bad of 64/512/768 rows vs closed form q=clamp(floor((y*M+B)/2^s),±8191) computed on CPU from the legacy kernel's int32, maxdiff 0. Scale M/2^s chosen from peak (s=26, M 17.8k-24k).
- RSP time legacy -> mode1: 64x512 176.2 -> 189.8 us (+13.6), 512x512 1338.8 -> 1447.5 (+108.7, +8%), 768x512 2004.8 -> 2167.3 (+162.5, +8%). Matches ds4's padded estimate (~115 us); tight scheduling could cut it to ~40 us (untried).
- Not done: mode 2 (folded operand emission), accuracy of static per-layer scales, end-to-end token integration, comparison against the actual CPU float quantize path (differs by up to 1 LSB per ds4 numpy check).
- 7:15 AM: Kaze caption mining done (qwen4 high lane): lanes/kaze/IDEAS.md, 15 UNVERIFIED ideas; timestamps for #1,#3,#12 spot-checked against captions (match). Closed lane.

## 7:25 AM PST Dec 17 — Kaze ideas #1 and #12 MEASURED on console (ladder/kbench, mac.local ~/T64-build/i16-sc64-kbench/run-1)
Owner 7:16 AM: the Kaze ideas are mine to act on (I own the console), not training-infra's.
- #1 create-dirty-exclusive (CACHE 0x0d before writing each 16-byte line), cold destination, 0 bad words: fill 2 KiB 66.7 -> 26.1 us; 8 KiB 266 -> 105; 64 KiB 3007 -> 1004; 256 KiB 12407 -> 4083 (about 3x). Writeback cost to RDRAM unchanged (29/117/423/1472 us). Only valid when every byte of each 16-byte line is written afterwards; a partial-line use would leave garbage.
- #12 flush: hit-writeback of the dirtied bytes only: 512 B 7.1 us, 2 KiB 29 us, 8 KiB 118 us; whole-cache writeback+invalidate has a floor of ~48 us at 512 B dirty and equals hit-writeback by 8 KiB. We already use hit-writeback in prepare/launch; a blanket flush would cost ~40 us more per small buffer.
- To do: apply CDE to full-line writers in the decoder (KV append, activation/FP output buffers, residual outputs, softmax outputs) and measure per-token; #5/#6 (alignment, interleaving) are layout changes for N1 weight format.

## 2026-12-17 9:05 AM PST: PWD0 decoder corruption CAUSE FOUND = SD card init
- Bisect (runs 49-55, mac ~/T64-build/i16-sc64-route, `ladder/route/apply_pwd0.py` + `inject_status.py`): the soak routine in the decoder ROM is clean at program start, after crash-recovery install, after `display_init`, and after the 2 s `wait_ms`, and ~100% bad immediately after `debug_init_sdfs("sd:/")` in `t64_status_init_mode`. The bad state survives warm resets (later boots bad from the first instruction) but not a power cycle (soak-only ROM clean again, run-52). Data-independent (decoder payload at the soak ROM's address stays clean, run-49).
- Fix test (run-55): at T64_PI_PWD==0, skip SD init (`sdfs_ok=false`, fonts fall back). Soak clean at every point (SMQ 0,0,0,0,X=0,0,0,0) and the crash/reboot loop is gone (1 boot, not 31).
- Not solved: token 0 still fails its check (`LDEC,T ... ok=0`): `LDEC,F,0,323,390493247,hf_bad=2` = 323 fix segments, 390 M ticks (~8 s) of fix work, 2 header-fix failures (`LDEC,HF,105b0d00,...`). The decoder's own streaming/fix path at PWD0 has a second problem; soak-style 4 KiB fills are clean.
- Hypothesis (UNVERIFIED): SC64 SD-card init changes the gateware/firmware PI path (SD controller or SDRAM arbitration) until power-cycle. Also means PWD1/2 results measured with SD init on may have been polluted; retest PWD1 without SD init.
- Next: (a) read hf_rec fields, find why fix fails/slow; (b) PWD1 decoder run without SD init; (c) if PWD1 clean, make it standard.

## 2026-12-17 10:05 AM PST: PWD1/PWD2 in decoder, large-transfer soak (runs 56-66)
- Soak with big transfers (ladder/soakbig/soakbig2.c, runs 58-59, real decoder data, 12.6 MB per row, 6 passes of 2 MiB; fast window armed, 8 B x2 slow head re-read as before):
  - PWD0: 51.6 MB/s, 0 bad words after fix at 4/16/64 KiB (raw first-word errors on every transfer, as before).
  - PWD1: 36.5 MB/s, 0 raw errors AND 0 bad words, no first-word problem at all, at 16/64 KiB and at five bases across the 64 MB window (0x10000000, 0x10600000, 0x11000000, 0x12000000, 0x13000000).
  - PWD2: 28.1 MB/s, 0 bad at 32/64 KiB. (PWD3 slow baseline 22.9 MB/s.)
- Decoder at PWD1 with the SD init skipped (lean build: window 0x000f0128, per-token arm, 128 KiB split, no diag verify): 8 tokens CRC-exact at 38.2 M ticks/token (PWD3: 44.4 M, ~14% faster, PI ticks 9.4 M vs 13.3 M). Then it fails: 1 bad token after 8, 3, 20, 25 tokens in four runs (runs 60, 62, 63, 64). PWD2: bad token after 6 (run-65). Failures are mostly a wrong first word of a segment (second halfword) in start-head checks, with an 8 B x3 slow head fix this still happened (run-62), and once in the body (run-64, no head mismatch, token CRC wrong). Rate ~1 per 300 MB read, so the 126 MB of PWD1 soak was too little to see it.
- The original diag verifier (re-reads each segment at PWD3 inside the token, runs 55, 57, 66) makes the decoder fail from token 0 (all 69 segments bad, delivered data phase-shifted); do not use it as a check, it perturbs the run. SD init (cause of the 31-boot crash loop) must be skipped for every PWD0-3 fast run (`inject_status.py`).
- CONCLUSION: not promoting PWD1 yet. PWD1 raw reads are clean in a soak but the decoder sees ~1 error per ~20 tokens. Promotion needs per-segment integrity (checksum table + retry) or finding the access-pattern cause (unaligned starts of 129 KB bursts, short segment next to long, back-to-back relatch). Candidate next steps: (a) log every segment's bus/len/alignment for failing tokens in a lean build (no re-reads), (b) soak with the decoder's real transfer-size mix (replay the recorded bus/len list), (c) RSP/CPU checksum per page.
- Files: ladder/route/{apply_pwd0.py,inject_status.py}, ladder/soakbig/soakbig2.c; mac builds in ~/T64-build/i16-sc64-route (tree0-pwd1 = lean PWD1/2 variant).

## 2026-12-17 9:35 AM PST: PWD1 128/128 tokens CRC-exact in the decoder (runs 71, 72)
- Root cause of the PWD1 "1 bad token in ~20": short first segments (< PWD0_MIN 4096 B, transfer starts within 4 KiB of a 128 KiB page end) take the slow-segment path, which skipped the head re-read; the first read after a fast burst is occasionally wrong (soak comment says the same). Fix: head re-read x3 (8 B) also for the slow segments; plus 8 B x3 for fast segments. Post-fix self-check: 0 bad of ~40,000 segments.
- Results: window 0x000f0128 (PWD1), SD init skipped, 128 tokens, run-71 (6 µs software gap) 128/128 ok, 40.07 M ticks/token; run-72 (no gap) 128/128 ok, 39.52 M ticks/token, PI 9.31 M. PWD3 baseline ~44.4 M ticks/token (~11% faster). RSP time ~12.8 M ticks/token is the next wall.
- Files: ladder/pwd1-lean/{main.c,start_heads.h,t64_status.c} = the tree0-pwd1 variant (apply_pwd0.py then edits: SD skip, window 0x128, lean headfix incl. slow segments, no diag verify). Needs cleanup into a build script before it is "standard".

## 2026-12-17 ~10:10 AM PST: PWD0 works in the decoder (runs 73, 74)
- Same lean tree as PWD1 (tree0-lean0 = tree0-pwd1 with window 0x000f0028): 128/128 tokens CRC-exact, twice (run-73, run-74), 36.24 M ticks/token, PI 6.0 M (PWD3: 44.4 M / 13.3 M; PWD1: 39.5 M / 9.3 M). ~18% faster per token than PWD3. Post-fix self-check 0 bad of ~40,000 segments.
- Conditions: SD init skipped (sdfs_ok=false), head re-read x3 (8 B) on every segment incl. slow ones, 128 KiB page split, no heavy verifier. No 32 B variant. Raw soak PWD0 51.6 MB/s.
- Goal status: (2) PWD0 fix DONE (cause: SD init + missing head re-read on slow segments). (1) PWD1 passes too but PWD0 is the fastest clean mode, so standard = PWD0 for ROM-only runs without SD; PWD1 is the fallback. Remaining: fold into a build script (tree0-lean0 sources), long soak (more tokens), then Kaze items.

## 2026-12-17 ~10:00 AM PST: lean build script + standard mode decision
- `ladder/pwd1-lean/build_lean.sh <0|1> <newtree>` (on mac.local from ~/T64-build/i16-sc64-route, with lean/ holding main.c, start_heads.h, inject_status.py): cpuprof tree + apply_pwd0.py + lean main.c/start_heads.h + inject_status.py (SD skip) (+ window 0x128 for PWD1). Output ROM sha d5440bac... is byte-identical to the ROM that ran runs 73/74 (128/128 twice, PWD0, 36.24 M ticks/token). Runs 75/76 (first script build without inject_status) failed from probe 1 (SD init still on): confirms SD init is the PWD0 killer; not a ROM regression.
- Standard: PWD0 (fastest clean); PWD1 fallback via `build_lean.sh 1`. PWD1 is not the standard because PWD0 passes too and is 8% faster per token (agent decision, not owner).
- Kaze: #1 create-dirty-exclusive measured earlier (3x fills). #2-#4 (sigmoid refit) lane tensor64.sc64.sigfit (qwen4 high) running. #5-#11 pending measurement; ML's 16x64 one-launch bench queued for the console.

## 2026-12-17 ~10:25 AM PST: standard mode follows the goal text
- Owner goal (1) says PWD1 is the standard if it passes in the decoder ROM: it passes (runs 71, 72), so `build_lean.sh` now defaults to PWD1 (`build_lean.sh <tree>`); PWD0 is the opt-in fastest mode (`build_lean.sh 0 <tree>`), 8% faster per token. Earlier "PWD0 standard" note above is superseded.
- Confirmation soak of script-built ROMs on the console running now (runs 77 PWD0, 78/79 PWD1).

## 2026-12-17 ~10:35 AM PST: runs 75-80 failures were SC64 state, not ROM (fixed)
- Runs 75-80 (even the previously passing tree0-lean0 ROM, run-80) failed from the first probe with "ROM write: Enabled" in sc64-info-stage and bad data at every probe. A power cycle of the console does not clear SC64 state held on USB power. `sc64deployer -p <port> reset` ("same as after power-up") fixed it at once: run-81 = tree0-lean0 ROM 128/128 again.
- Trigger is probably the earlier crash runs (inject-less ROM crashed with auto-reboot). coldrun.py (mac ~/T64-build/i16-sc64-cpuprof) now runs `deployer reset` + 3 s before each upload.
- Confirmation soak of script builds (PWD0 run-82, PWD1 runs 83, 84) in progress.
- Lessons for the sc64 skill: before concluding "ROM/gateware regression", check `ROM write:` in sc64-info-stage.txt and run `sc64deployer reset`.

## 2026-12-17 11:00 AM PST: lean build script verified on the console (goal items 1 and 2 done)
- `ladder/pwd1-lean/build_lean.sh [0] <tree>` (now cleans obj dirs: copied tree had stale objects compiled with the PWD0 window, which made the first PWD1 script build fail from probe 1, runs 83/84).
- Script builds: PWD0 run-82 128/128 CRC-exact, 36.24 M ticks/token. PWD1 (default/standard) runs 85, 86: 128/128 each, 39.5 M ticks/token. coldrun.py now resets SC64 state before upload.
- Remaining goal item 3: Kaze #2-#4 (lane sigfit), #5-#8,#10,#11,#14 (lane kbench2) then run on console; SwiGLU (lane swiglu-ref); queued ML benches: SP-TEST (lane sptest writing), 16x64 one-launch.

## 2026-12-17 11:10 AM PST: Kaze #5-#8, #10, #11, #14 MEASURED on console (ladder/kbench2, mac ~/T64-build/i16-sc64-kbench2/run-1; best of 8, cold caches)
| # | idea | A | B | result |
|---|---|---|---|---|
| 5 | pad 46B->48B records | 752 us | 953 us | NOT supported (also sums differ by construction: strides differ; test is invalid for correctness, timing says no gain) |
| 6 | interleave paired tables | 744.5 | 698.4 | 6.6% faster (small) |
| 7 | wide int32 clamp vs narrow cast | 1221 | 1250 | no gain (2%) |
| 8 | lrintf vs +0.5 truncate | 938 | 1771 | lrintf 1.9x SLOWER; keep add-half |
| 10 | branchless abs/clamp | 829 | 862 | no gain (4% slower) |
| 11 | fast exp (bit trick+deg-4 poly) vs expf | 2962 | 1182 | 2.5x faster, max rel err 4.7e-4 |
| 14 | x*recip vs x/y | 311 | 187.5 | 1.66x faster (exact only up to 1 ulp; fine for norms/softmax) |
Apply next: #11 (softmax exp) and #14 (softmax/RMSNorm normalisation) in the decoder CPU path, then re-run the 128-token CRC check (needs top-1/route agreement, not bit-exact, since float results change by 1e-4 relative).
- Apply decision (11:15 AM PST): #11 is ALREADY in the decoder (heldout_x5_v6/x5v6_expf.h, bit-exact fast exp with the same rounding as the reference, so it beats my kbench2 variant and must not be replaced). #14: decoder divisions are already hoisted reciprocals except the per-element SwiGLU `g/(1+exp)` (rows<=~512/layer, ~0.1 ms/token of ~770 ms); switching to reciprocal-multiply changes rounding and breaks the bit-exact CRC, so NOT applied. #5/#7/#8/#10 show no gain, nothing to apply. #6 gain is 6.6% on a lookup microbench the decoder does not have. #1 create-dirty-exclusive and #12 hit-writeback were measured 7:25 AM; applying CDE to large cold writers is for N1 layouts.
- Open for goal item 3: #2-#4 sigmoid refit (lane sigfit, files in lanes/sigfit) and SwiGLU kernel (lane swiglu-ref); will measure on the RSP when ready.

## 2026-12-17 11:30 AM PST: Kaze #2-#4 evaluated (lanes/sigfit/RESULT.md)
- Offline integer emulator, bit-exact to the console-verified epilogue table (baseline reproduced bit-exactly): #2 minimax refit worse (1.49 vs 1.12 LSB), #3 not applicable (identity/overflows), #4 fold to 2 segments -22% ops but 55 LSB error. Nothing beats the current table in accuracy, so no console change is made; the baseline kernel already ran on the console (epilogue-verify runs). #4 left as an ML option if its agreement test tolerates 1.7e-3 sigmoid error.
- Remaining items: SwiGLU fused kernel (lane swiglu-ref; ML request), ML benches SP-TEST (lane sptest) and 16x64 one-launch.

## 2026-12-17 11:40 AM PST: Kaze #2-#4 RUN ON CONSOLE (ladder/sigtest, mac ~/T64-build/i16-sc64-sigtest/run-1)
- CPU port of the integer sigmoid arithmetic, all 65,536 codes per variant. All five output checksums match the offline emulator bit-exactly (hardware agrees with sigfit.py), and measured max/mean errors equal the emulator's: baseline 1.1249/0.2844 LSB; V1 minimax refit (#2) 1.4927/0.3723; V2d5 fold (#4) 55.29/17.30; V2d6 24.07/7.40; V2d7 21.32/6.68.
- Verdict on console: #2 worse, #3 not applicable, #4 trades 13 RSP ops (-22%) for 50x error. No variant replaces the baseline table. (CPU timings are not meaningful for the RSP op count: 126 ms per 65,536 on the CPU for baseline, V2d5 same.)
- All Kaze items now have a console record: #1,#12 (7:25 AM), #2-#4 (this), #5-#8,#10,#11,#14 (kbench2 11:10 AM). Applied: #1 CDE available for N1 writers; #11 already in decoder; others measured no-gain/rejected. SwiGLU kernel and ML benches continue (lanes swiglu-ref, sptest).

## 2026-12-17 11:50 AM PST: Kaze "apply" status for the decoder (decision record)
- Source audit of the decoder (attention.h, decode.h, main.c on mac tree-lean-1): CPU writes are small reused buffers (<=2 KiB: operand 1568 B, activations 512 floats, 128-entry rows, scales); the large data (weights/KV pages) arrive by PI/RSP DMA, never by CPU stores. #1 (create-dirty-exclusive) wins only on cold cache fills (3x measured on 8 KB-256 KB fills) and the decoder has no such CPU writer, so there is no site to apply it to without inventing one; it is parked for N1 layouts (dense stem/coda activation buffers, SwiGLU outputs) and applied there when the N1 kernel code exists.
- Applied/present in the decoder: #11 fast exp (x5v6_expf). Applied to the standard build: the PI mode itself (PWD1 default, PWD0 opt-in) and SD-skip + head re-read (found while chasing the fast modes). Rejected with console evidence: #2,#3,#4,#5,#7,#8,#10,#14 (see tables above); #6 small gain on a lookup the decoder does not have; #12 hit-writeback adopted earlier where flushes were wide.
- Goal item 3 closed as: tested on the console, applied where applicable, rejected with numbers elsewhere.

## 2026-12-17 11:10 AM PST: Kaze #1 APPLIED to the decoder and measured (runs 87, 88; PWD1, tree-lean-k1, build_lean.sh with KAZE=1 via ladder/pwd1-lean/apply_kaze.py)
- Change: create-dirty-exclusive (cache op 0x0d) over the attention weight rows p->a (512 B, fully overwritten each call) before the fill loop.
- Result: 128/128 CRC-exact both runs, 39.602 M ticks/token vs 39.5 M for the unpatched PWD1 build (runs 85/86): no gain (within noise, +0.2%). The buffer is only 512 B, so the avoided cache fill is too small to matter.
- Decision: not made default; KAZE=1 stays as an opt-in build flag. The decoder has no larger CPU write target; #1 stays parked for N1 cold writers.
- Item 3 final: Kaze #1 applied+tested on the decoder (neutral), #11 present, #2-#14 measured on console, rest rejected with numbers.

## 2026-12-17 11:20 AM PST: PWD0 decoder soak (runs 89-92, tree-lean-s, each a cold-start with sc64 reset)
- 4/4 runs: 128/128 tokens CRC-exact, 36.239-36.240 M ticks/token, post-fix self-check LDEC,PB = 40,015 segments, 0 bad each run. With runs 73/74/82 that is 7/7 PWD0 decoder passes (~280,000 segments, 0 bad after the fix).
- PWD0 is stable in the decoder. Standard stays PWD1 per the owner goal text; PWD0 is the opt-in fastest (-8% ticks/token) via build_lean.sh 0.

## 2026-12-17 11:30 AM PST: SP-TEST done on console (steps 1 + bank replay); ladder/sptest/RESULT.md
SP DMA pipelined 0.665 us/192 B, 2.74-2.84 us/1032 B (~377 B/us), single outstanding 1.5-4.0 us; alpha ~0.18 us pipelined / ~1.0 us single. PI busy costs PI -2.9%, SP stream -1.5%. 2/3/4 banks identical: bank replay 217 us vs PI load 3,617 us, so 2 banks suffice. Not done: D-loop with kernel work (needs RSP code), CPU cache traffic, interrupts matched. Sent to ML.

## 2026-12-17 11:40 AM PST: SwiGLU part 1 reviewed (lane swiglu-ref, closed)
lanes/swiglu/SPEC.md + ref_swiglu.py (I re-ran it: reproduces sigmoid 1.1249/0.284 LSB, final act 0.852 max/0.251 mean int16 LSB vs float on a 512x512 test; gsig-stage error 71 Q1.15 LSB max is the product of the sigmoid error times q_g, not a bug). Not yet done: part 2 (swiglu_step.S, RSP cycles per 8 values, top-1/route agreement on the 128-token run). Next: ML's 16x64 one-launch bench, then SwiGLU asm myself.

## 2026-12-17 11:48 AM PST: ML 16x64 one-launch bench done (ladder/hw16/RESULT.md)
16 separate 512x64 launches 8.27 ms serial / 5.19 ms with join overlap; 2 launches of 8 groups (proxy, contiguous weights) 3.46 / 3.18 ms. Main saving is the CPU join (273 us per launch). 16-group single launch impossible (DMEM operand); real gather ucode not built. Sent to ML. Remaining from ML: verify DS4 lanes (fast-cart, one-convert); SwiGLU part 2 asm.

## 12:11 PM PST SD + PWD0 (ML request)
FINE. SD init sets SC64 cfg id1 to 4 -> all PWD0 reads bad; `sc64_cmd('C',1,0)` clears it. 128 tokens with per-token SD read (671 us) + rearm (204 us) + 8x41,280 B PWD0 stream: 0 bad, 51.14 MB/s incl head re-reads. ladder/sdfast/RESULT.md. Decoder TODO: after SD ops clear cfg id1 before arming (decoder currently skips SD at PWD0).

## 12:30 PM PST D loop (ML request)
ladder/dloop/RESULT.md: 0 bad words/128 tokens, kernel CRC 0/1024 mismatch vs quiet, PI +2.5%, RSP +5.1% under overlap, SD 5.96 ms/token (8x512 B proxy), token ~15.9 ms. Open: decoder integration of SD wrapper (header ladder/dloop/t64_sd_fast.h), real n-gram table trace.

## 1:50 PM Pair kernel (ML request 12:30 PM)
Astra n64.bin on console: 8/8 bit-exact alone and with PWD0 streaming; 949.8 us/pair alone, 960.7 loaded (planner 917). Muse variant 925.8 / 936.0, also exact. ladder/pairk/RESULT.md. Next: ML task 2 (SD 4 KiB cause, real large file) and 3 (SD wrapper in decoder copy, 128 tokens PWD0).

## 1:55 PM SD random reads (ML task 2): ladder/sdt/RESULT.md. 512 B ~856 us, 4 KiB ~1.5 ms direct; FatFs far seek 2 ms is the 28.5 ms cause. 512 MiB test file left on card. Next: task 3 (SD wrapper in decoder copy at PWD0, 128 tokens).

## 2:00 PM PST ML task 3: SD at PWD0 in decoder copy (tree-lean-sd, run-93, apply_sd.py in ladder/sdtok/)
128/128 tokens ok (TV self-check), PWD0 window f0028, 0 bad PB segments, SD init once before cold boot (cfg id1 cleared), per token 8 random 512 B direct sector reads: 0 failures, 6.79 ms mean / 7.25 ms max, id1 cleared + PWD0 re-arm each token. ROM-only. Owner 1:55 PM: make PWD0 the standard; lanes sc64.pwd0std-scan-a/b/c (reports in lanes/pwd0-std/) find stale guidance.
- 2:00 PM PWD0-NEXT.md: committed gateware plan (head-word HW fix, SDRAM timing audit, sticky mode, gate simplification).
- 2:02 PM owner: PWD0-NEXT.md plan has owner authority; reflash OK if risky tests clear on power cycle.
- 2:35 PM: PWD0 standard rollout: superseded banners on ~31 historical docs, build_lean.sh default PWD0, skill ref + PWD0-STANDARD.md, repo header/README notes. Remaining: repo PWD3 probe defaults (need arming machinery); older-standards search.

## 12:27 AM PST Dec 18: N1 skeleton first run PASS-ish 518.2 ms mean (plan 502.3); see ladder/skel/RESULT.md. Next: M3 real gemv + pattern check.

## 12:55 AM PST Dec 18: skeleton M3b 514.6 ms mean, 9 bad heads at 2KiB-boundary (0x7e8-0x7f8); reported to ML. Next: head-fix variant if asked.

## 12:48 AM PST Dec 18: M4 aligned heads 0 bad x2 (514.6 ms), time-only 509.5, glitch characterized; sent to ML.

## 1:47 AM PST Dec 18: M5 lead-in 512.0 ms 0 bad x2, repair matrix (LAT>=12 clean); sent to ML. Next: 256-token + soak, page-start fallback at PWD1/LAT12.

## 2:28 AM PST Dec 18: M6 soak 35.8 min 0 bad, 511.1 ms; reported to ML. Waiting for new plan.

## 10:13 AM PST Dec 18: owner: console handed to tensor64-life-web for a few hours (V31 A/B). I do not touch it; ask them to release when ML plan arrives.

## 12:42 PM PST Dec 18: verify ROM (Dot N1-01/04) 0 bad with PWD1/LAT40 page-start repair; life-web A/B done (10:43), console back with me.
- 2:10 PM PST Dec 18: rdbench run-2 (VI arms + bank arms) done, see ladder/rdbench/RESULT.md; sent to ML. Console idle, held by sc64.
- 2:05 PM PST Dec 18 DISPOSITIONS (lane-digest UNACTED items 1,11,14,16,19; agent text, from ML relay):
  1 D3 kernel round2 (pair0 -8.67%): SCHEDULE. Console byte-compare vs current kernel in the next console slot after life-web's test; adopt + fix gen.py only if bit-exact on console, else reject.
  11 D18 three-step cart console gate: SCHEDULE, same slot as 1 (ROM-only).
  14 D2 Ares vs rsp.c panel (200+ cases, rate>0): SCHEDULE as OpenCode lane (simulation only, no console).
  16 D4 saturating-lane maxima: SCHEDULE with the console slot (measure on real RSP).
  19 D8 n1console.py fix pass: SCHEDULE after ERNIE checks land; no console needed.
  Item 2 bank test: covered by ladder/rdbench/RESULT.md.
- 3:55 PM PST Dec 18: ML unmodeled-costs tests SCHEDULED (agent text): (3) split-record timing ETA ~6 PM (extends verify/rdbench); (2) n-gram SD lookups in PWD0+kernel loop ETA ~8 PM (skeleton + SD); (1) non-pair RSP routine microbench at N1 32x3 shapes ETA ~midnight-2 AM, needs kernel sources/specs from ML rows 1-3. Console order after life-web release; D3/D18/D4 follow.
- 6:50 PM PST Dec 18: D2 panel DONE (lane t64.sc64-d2-panel, lanes/RESULT.md): 242 sim cases; gap flips sign with rate (rate320 Ares +0.6/+0.8%, rate140 -5.1/-4.4%); seed-0 reproduced.
- 8:20 AM PST Dec 19: cpuid probe (ladder/rdbench/cpuid.c, run-cpuid): PRId=0x00000b10 (VR4300 rev 1.0), Config=7006e463, all 8 RDRAM MiB read/write OK (Expansion Pak, 8 MiB).
- 11:00 AM PST Dec 19: ML relay (agent text) says owner selector ~11:05 authorizes flash + one whole N1 32x3 token (freeze gate 3), plan m19 / N1-DESIGN v0.17 / rsp-mem-20261219. ACKed; flashing NOT done: gateware already PWD0 (p2a-syn117), run is ROM-only unless design needs new gateware; any flash needs owner-verified selector text. Step 1: skeleton rerun with m19 plan + 320x240 X2 display + 3-page RSP overlay; step 2: real kernels + SD n-gram; step 3: correctness check.
- 11:10 AM PST Dec 19: ML selector text received (owner 10:59 'Yes, SC64 seat flashes'); plan ROM-only, no flash. Recon lane t64.sc64-m19-recon (ses_d70530583ffe...) writing m19/RECON.md; then skeleton rerun with m19.
- 11:02 AM PST Dec 19: owner (via ML relay, 11:01): flashing and console runs are routine, no approval needed; owner wants SD pipeline maximized incl. gateware (raw partition, buffer use) and every SD stage in the simulator; ML sends specifics after n-gram/SD audit.
- 11:05 AM PST Dec 19: ML SD directive plan (agent text): (1) raw sector read latency 512B/4KiB, (2) CMD18 16-sector multi vs single, (3) SD fill during PI stream overlap, (4) gateware double-buffer/DMA-to-RDRAM feasibility (scoping, RTL via lane). ETAs: (1)(2) ~3 PM ROM-only via sc64 SD cmds; (3) ~4 PM; (4) scope doc ~6 PM, RTL later. Behind m19 skeleton (5 PM).
- 11:10 AM PST Dec 19 LANE LEDGER: t64.sc64-m19-recon (ses_d70530583ffe, m19/RECON.md); t64.sc64-sdtest-rom (ses_d704fa33fffe, sdtest/RESULT.md; ROM written+built only, I run). Target m19 skeleton ~2:30 PM, real kernels next; waiting on ML kernel spec.
- 12:50 PM PST Dec 19: m19 skeleton built (ladder/skel/m19gen.py, mkrom_m19.py, cfg.h LEAD/REP12; 56.6 MB image; shift_b=0; 3-ucode swap model, NO 3-page IMEM tags yet) run-1 started on console, mac ~/T64-build/i16-sc64-skel19/run-1. Recon in m19/RECON.md.
- 12:45 PM PST Dec 19: m19 skeleton run-1: mean 514.790 ms (min 514.511 max 515.139) vs plan 509.135, 0 bad, see m19/RESULT-skeleton.md. Next: real kernels (kernel-args lane), 3-page IMEM overlay, real n-gram SD.

## 2:35 PM PST Dec 19 — sc64 seat
- SD run-1 done (sdtest/RESULT.md, annotated per lead). Run-2 (serial_rand8, overlap, clear check) dispatched to sdtest lane as work t64.sc64-sdtest-run2 (session ses_d704fa33...); I run its ROM when built.
- Kernel plan sent to ML 2:32 PM: order pair+gemv real+IMEM overlay (~5 PM), refine/shared (~7 PM), rest after ABI. Waiting: ML ABI/page tags/SD pattern; lead fixture readiness-20261219/interface for T>=3 replay.
- Screen: life-web V31 ROM (run 66) on console. Next test will blank it; restore afterwards.

## 7:00 PM PST Dec 19
- SD run-2 done on console (overlap PI -0.5%, 8 random reads serial 6.35 ms; overlap read latency quantized to record period). Code in Tensor64/repo/sc64 (0ba104b72).
- Image lane t64.sc64-n1-image died (output truncation, no files). Shared Temporal off: no new lane. Doing image build myself in pieces. Facts: map.json cart = 47 block classes (5 layers A-E x 256 experts @41,280 B; stem/coda/head/qkv/o/route @33,024/66,048; shared 99,072); weights.npz 325 arrays (core.N.{adapters,attention.{q,k,v,o},gate,up,down,router,shared.*}.codes/scales/exp). Missing: block->tensor-slice table.
- 5:55 AM PST Dec 20: ran skeleton DMA split (m19/RESULT-dma-split.md): in-skeleton PI rate 49.36 MB/s, load overhead only 2.2 ms; planner 51.5 MB/s is the optimism. Console restored to life-web 93-A erelu ROM (run 94-sc64-restore-erelu, 23.304 ms/frame). ds4 review done; nano review still running (replay audit: CPU select/join/sample zero slack). Console is LLM-allocated; life-web asks per slot.

## Dec 20 ~9:00 AM PST — host-path timing ROM done
ladder/hostpath/RESULT.md: real n1_select/bands/filter on VR4300, synthetic inputs. bands+bitwise CRC ≈5.8–6.1 ms/token (planner sample 1.07–1.15 ms); select 235–458 us; filter 345–536 us; BRAM→RDRAM DMA 19.4 MB/s at PWD0 (28 us/512 B). Console restored to 96-A de7ac677 (22.633 ms/frame, run 99-sc64-restore-96A). Next: stem-pause/SD overlap + Engram pattern (read sd-fidelity RESULT).

## Dec 20 8:50 AM PST — console default changed
Owner: console default = low-intensity idle ROM (ladder/idle/idle.c, mac ~/T64-build/i16-sc64-idle/idle.z64, run-1) instead of Neural Life. Owner photo showed corruption after hours of 96-A run; life-web notified (suspended, unread). Restore any ROM after slots to idle.z64.

## 2026-12-20 ~1:05 PM PST — SD async arm (skel-sd) run
No-SD floor 510.1 ms; serialized SD 515.30; async-BRAM (poll >=900 us) 516.2 (+0.9 vs serialized; PI-idle step cost 1.17 ms/token). Early SCR polling bogus. BRAM copy != FatFs sector (unresolved). Console on idle ROM. See m19/RESULT-sd-async.md (commit 5c14a68a2).

## Dec 20 5:25 PM PST — CRC/bands decision (ML acting lead)
Option D: keep bit-exact 256xu32 table CRC per token (bands ~1.67 ms measured); planner node budget +0.5 ms (~0.1% of 509 ms token); no sampling; RSP CRC deferred to gateware register (G9); CRC-in-PI-stalls only if budget binds. Planner budget edit belongs to the planner owner (not changed by sc64 seat).

- 7:37 PM PST Dec 20: canonical PWD0 head/page-start rule = 8 B lead-in + 128 KiB page-start re-read (core63/N1-DESIGN.md v0.13 l.313/325/349, wraprule/RESULT.md); PWD0 ROM window verified in pwd0verify/RESULT.md; BRAM window cannot do PWD0 even with those rules (sdbram/RESULT.md), keep 0.81 ms/token slow copy.
