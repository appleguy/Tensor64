# RDRAM timing ladder: closure matrix and open items (SCO-80)

**PHYS records, HOST/ANALYTIC synthesis, UNCLEAN, no independent review.** Written by the Tensor64 Lead on 2026-10-29 in answer to the owner's 18:26Z/18:27Z comments on SCO-80 ("status and path to closing", "I hope the RDRAM overclocking ladder has been finished") and the CEO's 18:42Z request for a finite matrix. Every row cites its source; nothing was re-measured for this note. All results are for console SC64A9NQ69 with its 8 MiB Expansion Pak and one cartridge; none is a manufacturer-safe range.

Field order for RAS_INTERVAL (device register 6): precharge / sense / implicit restore / explicit restore. Boot value on all four selectors: `1/7/10/4` (`0x040a1c10`). Chip 4 and chip 6 (the Pak) share one setting: a write to selector 4 reads back on 6.

## A. Per-device RAS_INTERVAL

| # | Domain | Setting | Outcome | Restoration | Effect on latency / bandwidth | Source |
|---|---|---|---|---|---|---|
| A1 | Chip 2 (onboard) | each field one step slower than boot | **corrupts** (words wrong: precharge 131,071, sense 131,070, implicit restore 2,088, explicit restore 65,452) | not itemized in the note | n/a (data wrong) | `2026-10-21_rdram_ras_physical_results_v1.md` |
| A2 | Chip 2 | each field alone tightened | bit-exact down to **0** | not itemized in the note | row-miss -0.03% to +0.09% of boot | same |
| A3 | Chip 2 | `1/2/2/2` | **pass** | not itemized in the note | within the same band | same |
| A4 | Chip 2 | `1/1/1/1` | **pass**, full verify + 3 s dwell (the fastest tested correct setting) | not itemized in the note | within the same band | same |
| A5 | Chip 2 | `0/0/0/0` | **fail** (88 words + 219 in dwell). Never replay. | not itemized in the note | n/a | same |
| A6 | Pak (4+6) | each field alone tightened | bit-exact down to **1**, 25 of 25 boots | IPL3 restored boot RAS on every boot | row-miss -0.014% to +0.009% | same |
| A7 | Pak | `1/1/1/1` | **fail**: 370k-396k words wrong, PI check bad, CPU crash on 25 of 25 boots (the old ROM kept its stack on chip 6). Never replay. | IPL3 restored boot RAS every boot; session ended at the first auto-reboot; park ROM | n/a | same |
| A8 | Pak, code and stack on chip 0 | `1/2/10/4` (sense 7→2) | **pass** (SCO-80 qitem `...172833`); capture diagnostic/partial for provenance only (logger inserted host timestamps) | all four selectors read back `1/7/10/4`; park ROM; no reset | PI 64 KiB 583,312 → 583,363 ticks, SP 64 KiB 8,531 → 8,507; no resolved change | `missions/n64-runtime/slices/02-hardware-loop/NOTES.md` "First physical Pak timing-write rung" |
| A9 | Pak | `1/2/2/4` (implicit restore 10→2) | **pass**, strict capture-bound | readback `1/7/10/4`; park ROM; no reset | PI 583,344 → 583,330; SP 8,528 → 8,532; no material change | same file, "Second physical Pak timing-write rung" |
| A10 | Pak | `1/2/2/2` (explicit restore 4→2), first run | guest `DONE,status=passed`; **capture diagnostic/partial** (two records fused, strict check failed) | readback `1/7/10/4`; park ROM | no accepted gain | same file, "Final Pak explicit-restore physical rung" |
| A11 | Pak | `1/2/2/2`, **rerun with the record-framing repair** (ROM `68c80607...`, source `f225a157`), 2026-10-28 19:29:23Z-19:32:35Z | **pass, strict v2 verifier passed**: 182 lines, CRC `d032ceac`, 77 timing samples, 3 timing-write records; retention checks at 1/10/60 s, zero memory mismatches, zero PI/SP errors | final readback of selectors 0/2/4/6 = `1/7/10/4`; park ROM `019da4e5` read back; lock released; no reset, power cycle or retry | 14 paired medians (seven metrics x two Pak selectors) differ from the same-session control by at most **0.38%**, with mixed sign; PI 64 KiB +0.01% / +0.00%, row-miss +0.06% / -0.05%. Five of the 14 candidate medians sit just outside the control's seven-window min-max, by at most about 0.1%. **No resolved gain.** | private run summary `/Volumes/Vault/Agentic/Tensor64/working/rdram_timing_sprint/captures/pak_explicit_restore_4_to_2_candidate_dwell_meta_v1/run_summary.md` (not previously in the repository; this row records it) |

**Accepted RAS frontier.** Chip 2: `1/1/1/1`. Pak: `1/2/2/2` (strict-bound). **No tested passing setting changed latency or the PI/SP bandwidth beyond the repetition spread.** The measured mechanism is in the 10-21 note: the RI waits a fixed time before resending a missed request, so the device interval is a correctness margin, not a speed knob; the boot values already sit at the core minima, and a slower value is refused and reads back garbage (A1). A1 also shows a write to that register is effective on chip 2.

## B. Global refresh (RI_REFRESH, clean/dirty delay, boot 52/54)

| # | Setting | Status |
|---|---|---|
| B1 | CleanDelay 52→51→50→49→48, one step per run, restore after each | **never attempted** |
| B2 | DirtyDelay 54→53→52→51→50, one step per run, restore after each | **never attempted** |

The plan (`2026-10-25_rdram_timing_sprint_plan_v1.md`, "RI refresh phase") allows these only after a clean RAS phase and a recorded recovery decision. The RAS phase finished cleanly at A11. **Decision recorded here:** run B1/B2 as the last ladder items, one field and one step per run, stop the whole phase at the first integrity, timeout, crash or restore failure, and never claim chip 0 is protected (this register is global). A physical power cycle, if one were ever needed, remains an owner decision. ANALYTIC expected payoff is small: the 10-21 note bounds refresh at <= 0.48% of RDRAM-bound time (63.5 us refresh period), and RDRAM-bound time is not what limits a token (section D).

## C. Untested and out of scope

| Item | Why untested |
|---|---|
| Pak slow-control (one step *slower*, e.g. sense 7→8, with code on chip 0) | The Pak ROM of 10-21 had no slow phase. A1 proves the write bites on chip 2; the same positive control on the Pak would show that the Pak nulls (A8-A11) are real and not an ineffective write. Proposed as the first new rung (cheap, bounded to the Pak region, chip 0 holds code). |
| Pak combinations between `1/2/2/2` and `1/1/1/1` (e.g. `1/1/2/2`, `1/2/1/2`) | Not planned: no payoff is visible at any passing step, so descending only maps the failure edge. Do it only if B or the slow-control shows a response. |
| Chip 2 mixed settings between `1/1/1/1` and `0/0/0/0`; longer than 3 s dwell at `1/1/1/1` | Same reason: no payoff is visible at any passing step. |
| Chip 0 (recovery island) aggressive timing | Held at boot timing by design; **not tested, no inference made.** |
| DELAY, MODE / current control, RI_SELECT, RI_CONFIG, address select, device ID | Outside the sprint: no recoverable design (SCO-156 report recommends leaving them unchanged). MODE current-control bits and RI_REFRESH bit 16 move by themselves (SCO-164, SCO-188) and are masked in compares, not set. |
| Another console, another Pak, cold start, temperature | One unit only. |

## D. Why this ladder is not on the token-rate critical path

ANALYTIC, from measured terms: the weight stream is cartridge to RDRAM at 5.27 MB/s default and 19.46 MB/s at PI timing `(5,4,15,0)` (1.125 GiB bit-exact, `2026-10-24_fast_pi_soak_v1.md`), while RDRAM to SP DMEM moves 306-376 MB/s (transfer curves, SCO-80). The Q6 overlap pilot (17:25Z note) shows that from two positions up the vector unit, not the cartridge or RDRAM, sets the pace, with the cartridge setting the pace only at one position. A faster RDRAM row cycle would change neither term. This is an arithmetic argument from measured numbers, not a measurement of end-to-end speed. The related physical results that are *not* ladder rungs: row-pair kernel (+3.83 ticks per uncached load and +5.30 per store for a 2 KiB row conflict; bank and selector crossings free; `2026-10-29_rdram_rowpair_result_sco154_v3.md`), masked 1,089-case boundary and PI matrix (no placement effect above about 2%; `2026-10-29_rdram_boundary_matrix_masked_result_sco188_v1.md`).

## E. Path to closing SCO-80

1. Pak slow-control, then B1 and B2: up to nine short console runs (see section B), each preceded by a committed one-field specification and a host-tested ROM with chip 0 isolation, restore and readback. Build is a host task; the Lead runs the console.
2. After B1/B2 report a null or a stop, record the RDRAM timing hunt as closed for this console with the limits above. A positive response anywhere reopens section C items in order.
3. Move console time to what can still move tokens per second: the Q6 vector kernel (SCO-220 rank 1, decoded-weight reuse across positions, bit-exact against the integer oracle first), the PI setting's remaining headroom, and CPU-load panels for the overlap result.

## Residuals

Single console, single Pak, nominal 46.875 MHz Count clock (calibrated to +0.19% against the VI clock for the row-pair run only), seven-window medians, no randomized order, no independent review, UNCLEAN labels retained. The A10 capture stays diagnostic/partial and was not relabelled.
