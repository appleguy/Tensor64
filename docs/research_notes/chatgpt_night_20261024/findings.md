Reviewed by t64-codesign on 2026-10-24 (about 9:40 to 10:30 AM PDT) against the repo. Rule: a ChatGPT result is a proposal until I re-ran or re-read the cited repo fact. Labels: SIM = Tick/CP-SAT, MEAS-PHYS = console capture, HOST = host test. Nothing below touched a frozen prediction or added a contention term to Tick.

### Repo-work slots (commits in locked worktrees)

| slot | verdict | what I did |
|---|---|---|
| 06 Perfetto SIM trace per freeze | **INTEGRATED** | 4 cherry-picks (-x), 10 tests; event_sim suite 163 pass after integration |
| 08 repo hygiene | **INTEGRATED** | 3 cherry-picks, 4 tests; no evidence deleted |
| 13 Tick vs CP-SAT differential + causal ISR fix | **INTEGRATED** (010163ee) | CP-SAT env tests 418 pass, long sched test 11 pass, strict xfails gone. Finding kept: the ISR-pin fixed point was self-justifying (seed 169: an ISR charged to a work event stretched it until the same ISR looked like it landed inside); now causal. Slot 14's claim "197/200 Hold, 193/200 Sched" is the pre-fix state, superseded by the fix |
| 01 CP-SAT v2 finish | **REJECTED** | superseded by my own v2 (3b4aaed4) and slot 13's fix; same file, overlapping edits. Its worktree is kept as evidence only |

### Writeup and review slots

| slot | verdict | reason / action |
|---|---|---|
| 03 INT4 RSP GEMV microcode review | **CONDITIONAL, hardware lane owns** | Claim: saturating-high-word prefix mismatch in `rsp_scaled_i4`. Re-read `host_tests.log`: HOST-reproduced 32/32 positive and 32/32 negative vectors disagree between the source-derived old model and the compiled C oracle; the candidate (modular carry) agrees 32/32 and on 1,600 random rows. Caveat: the "old" side is a model derived from the assembly source, not the assembly run; EMU parity and a linked DMEM/IMEM check are still required before any console A/B. Not applied. Ticket to the hardware lane (t64-lead) with the zd result path |
| 10 RDRAM/PI/I-cache mechanisms | **APPLIED (matches my layout test)** | Its top-ranked probe is a 2x2 glue-layout / DOM1 crossover. I am running the layout arm now (fast ROM binary-patched to control DOM1, layout identical); see note 2026-10-24_fastpi_bias_layout_vs_contention_v1.md. Other six probes (I-cache conflict curve, CPU-PI-SP factorial) stay backlog, not scheduled |
| 12 Engram on SD | **PARTLY VERIFIED** | Verified in repo: `x5v6_main.c:743` guards the SD geometry with `X5E_LBA_MAX + 256` = 524,544 from `x5v6_engram.h`, while the ROWS12 table ends at LBA 847,055 (panel_source_corrections note). So the guard would not catch a card too small for ROWS12: a real latent weakness for any ROWS12 SD run. Not fixed here (ROM source, hardware lane). Its Hold 956.385 / Sched 946.440 SIM ms/token agree with my CP-SAT v2 note, but the Sched value is one iterate of a non-unique fixed point (946.412 to 946.440): do not quote the digits. Same-token SD-to-BRAM proposal: idea only |
| 11 Capacity maximization | **USE WITH CARE** | Numbers are SIM-TICK, extrapolated where it says so. Its G5 dense/12x 8K control is 836.201 ms while slot 05 quotes 836.243 for the same dense 8K shape: a 0.04 ms inconsistency (different options or revision); I did not resolve it, so quote neither as a frozen number. Three proposed experiments feed the existing capacity tracker; none is pre-registered by this review |
| 05 Factorised 16K head | **FEEDS TWO ASKS** | Matches my probe (linear in rows) and A34 (16K design target, 8K ships). Quality is not tested: GPU student trial still belongs to t64-training. Follow-up thread (zd 20261024-092928-97bb) was dispatched for the Tick event kinds |
| 04 KD pre-registration | **FEEDS Q16** | Reviewed as input only; a continuation thread (zd 20261024-092915-3251) was dispatched to bottom it out. Nothing is frozen until I pre-register and hand it to t64-training |
| 09 Freeze/score audit | **PARTLY ADOPTED AS CANDIDATE** | Its illustrative +-5 ms gate and 2 ms structural SD are its own choices, not owner policy. Consistent with known results (official A2 v1 no-SD fails, ~20% error). The "8 pairs minimum" rule is a proposal for the next freeze pre-registration, not applied |
| 07 Pipe v0 | **ACCEPTED AS DECISION** | Defer a general VR4300 pipeline simulator; keep Tick physical stage medians; keep the static softmax instruction inventory. Matches my Pipe plan (separate tool, feeds Tick). The one phase-bracket experiment is backlog |
| 02 Tick fidelity gaps | **NO RESULT** | ended after two bad turns; its question (six console experiments by information value) is partly answered by slot 10 and the layout test |
| 14 ChatGPT synthesis | **SUPERSEDED** | written before slot 13's fix was integrated; its ISR diagnosis is correct and is what the fix implements. Its "apply only after worktree-owner review" is done |

### Still open from the night
- Slot 03 patch goes to hardware lane only after EMU parity (no console A/B scheduled).
- Slot 12 SD geometry guard: fix needed before any ROWS12 SD ROM.
- Old threads are closed (zd followup refuses), so every nudge is a new dispatch; two were sent at about 9:29 (Q16 KD, 16K head); the RSP dual-issue task is queued behind the 2-thread cap.
