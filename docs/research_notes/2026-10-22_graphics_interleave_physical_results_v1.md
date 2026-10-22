# Graphics-interleave and CDB3 VI-off: current physical results (2026-10-22)

## Current acceptance status (turn 7)

**MEASURED-PHYS: graphics probe 3/3 strict PASS after one narrow RI fix.** Across five total attempted probe sessions: s1 generic guest integrity FAIL, s2 diagnostic FAIL (case 2 rep 1, only RI identity), s3/s4/s5 strict PASS (18 frozen cases x 5 reps = 90 independent records per session, 270 strict verified guest records total). The first two failed runs are preserved in Tensor64-Private. No case IDs/parameters changed from frozen SHA-256 a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545.

- **MEASURED-PHYS failed s1:** /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures/20261022T113348Z_probe_s1/ (ROM abd871c8…, generic fail before case results).
- **MEASURED-PHYS failed s2:** /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures/20261022T_diag_b0dc_s2/ (ROM b0dc39c6…, id=2 rep=1, ri_unchanged=0; all PI/framebuffer CRCs and sentinels PASS).
- **MEASURED-PHYS accepted s3:** /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures/20261022T_ri_mask_s3/
- **MEASURED-PHYS accepted s4:** /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures/20261022T_ri_mask_s4/
- **MEASURED-PHYS accepted s5:** /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures/20261022T_ri_mask_s5/
- Accepted guest ROM sha256 b91de02a1fbf198467fcf8861b0bdb79946b499d456d2bd0350a5c086c470ad6. RI_REFRESH bit 16 is documented volatile bank-phase state, so the committed 24106c1 guard masks only that bit while rejecting all other RI changes (compiled HOST regression PASS). No raw files moved into Git.

### Graphics measurements and frozen scorer

The original strict frozen scorer was rerun independently on each guest_usb.log. Per-case values below compare **MEASURED-PHYS probe-window duration changes** (median across three accepted sessions) with **SIM predicted CDB3 token-wall changes**. The last column is an ANALYTIC arithmetic difference only, **not a valid apples-to-apples physical SIM residual**, because the workloads and denominators differ. Do not tune the token cost model using these cross-workload differences.

| Frozen case | Variant | Placement | MEASURED-PHYS probe-window Δ (ms, n=3 median) | SIM token Δ (ms/token) | Cross-workload difference (ms, ANALYTIC only) |
|---:|---|---|---:|---:|---:|
| 0 | glyph_8x8 | onboard | +0.0001920 | +0.0000 | +0.0001920 |
| 1 | glyph_8x8 | pak | +0.0000213 | +0.0000 | +0.0000213 |
| 2 | two_lines | onboard | +0.0000341 | +0.0000 | +0.0000341 |
| 3 | two_lines | pak | +0.0000213 | +0.0000 | +0.0000213 |
| 4 | vi_off_decode | onboard | +0.0002219 | -0.6714 | +0.6716219 |
| 5 | vi_off_decode | pak | +0.0004949 | -0.6714 | +0.6718949 |
| 6 | vi_on_12pct | onboard | +0.0112085 | -0.5722 | +0.5834085 |
| 7 | vi_on_12pct | pak | +0.0111787 | -0.5722 | +0.5833787 |
| 8 | vi_off_low_res | onboard | +0.0692779 | -0.5994 | +0.6686779 |
| 9 | vi_off_low_res | pak | +0.0705536 | -0.5994 | +0.6699536 |
| 10 | anim_128x96 | onboard | +0.0000341 | -0.5372 | +0.5372341 |
| 11 | anim_128x96 | pak | +0.0000043 | -0.5372 | +0.5372043 |
| 12 | anim_160x120 | onboard | +0.0004480 | -0.4616 | +0.4620480 |
| 13 | anim_160x120 | pak | +0.0004949 | -0.4616 | +0.4620949 |
| 14 | dot_8x8 | onboard | +0.0116565 | +0.0187 | -0.0070435 |
| 15 | dot_8x8 | pak | +0.0112085 | +0.0187 | -0.0074915 |
| 16 | fade_128px | onboard | +0.0004864 | +0.0000 | +0.0004864 |
| 17 | fade_128px | pak | +0.0004736 | +0.0000 | +0.0004736 |

Full case-by-case machine result: codesign/graphics_interleave_v1/probe_score_strict_s3_s5_v1.json. The three samples show repeatable onboard-vs-Pak and graphics-write behavior (MEASURED-PHYS within the probe) but do not establish token-level improvements.

### Default-off legacy ROM byte identity (ANALYTIC/HOST-BUILD)

Three fixed-output controls rebuilt at **exactly the historical absolute path lengths**, staging byte-identical legacy main.c with the opt-in flag disabled. Exact expected.json, staged model assets match 3/3. Strict ROM diff classifier proves every changed byte falls inside an embedded absolute source path or the ROM_BUILD_ID string; zero other differences (no CRC-header exceptions required).

| Control | ANALYTIC differing bytes | ANALYTIC differing ranges | Other changed bytes |
|---|---:|---:|---:|
| SOL10 g3l2 | 51 | 19 | 0 |
| SOL10 g4l2 | 49 | 21 | 0 |
| SOL10 real g5l2 | 53 | 23 | 0 |

Committed proof: scripts/check_graphics_vi_off_builds_v1.py and scripts/build_heldout_x5_v6.py (commit b53098f). Detailed host manifest: /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/vi_off_host_comparison_v2.json. Historical ROM hashes remain historical, not re-labeled as equal hashes.

### CDB3 VI-off: first physical strict session (preliminary)

- **MEASURED-PHYS n=1 strict PASS:** /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures_cdb3_vi_off/20261022T_cdb3_vi_off_s1/
- ROM sha256 54d57ee45722383f23d191d5111797c685e0e05663f203f4df8aef78593afc29. This is the frozen opt-in build, three expected cases; run through sc64_session, SRAM CRC-checked and strict host oracle PASS. All raw USB/SRAM evidence retained privately. Generic legacy extractor reported an invalid META schema but the X5-specific strict verifier and run receipt both passed; the warning is kept in capture.log.
- **MEASURED-PHYS VI-off real g5l2, n=1:** p5_sd8_hold_steady 948.470229 ms/token; p5_sd8_sched_steady 947.954432 ms/token; p5_steady 930.322859 ms/token.
- **Historical MEASURED-PHYS VI-on hold median, n=3:** 950.983104 ms/token (independent earlier SOL10 captures).
- **ANALYTIC unpaired VI-off minus historical VI-on hold delta:** -2.512875 ms/token; **frozen SIM:** -0.671400 ms/token. ANALYTIC preliminary delta residual -1.841475 ms/token. Frozen SIM absolute value 950.3186 ms/token; ANALYTIC absolute residual against this session -1.848371 ms/token. This comparison is unpaired and the controls have different build IDs/path strings. Do not call the n=1 apparent improvement causal.
- Machine score: codesign/graphics_interleave_v1/cdb3_vi_off_physical_preliminary_s1_v1.json. **Two more independent VI-off sessions are still pending** before grading the SIM against n=3 physical measurements.

### Console and continuation

All sessions parked at teardown. SC64 reservation chatgpt-232a explicitly released; lock holder and live reservations both empty; worktree dist symlink removed. Worktree and agent branch retained; **no push**. Only two additional strict VI-off sessions and final n=3 report/scoring remain. Complete each as a single bounded locked command with >=60 seconds between sessions. The lead has pre-authorized these runs; no extra permission is needed.

---

## Earlier turn-6 first-failure report (historical, superseded by current outcome)


## Outcome and provenance

**STOP at first strict failure.** MEASURED-PHYS: one physical SC64/Expansion Pak probe session was attempted, and the guest reported an integrity failure before any CASE records were emitted. Strict verifier rejected it. Physical probe sessions: 1 attempted / 0 PASS. Physical CDB3 VI-off sessions: 0 attempted. No physical timings or simulation residuals are available. The session manager parked the console; the chatgpt-232a reservation was released and the console is free.

Raw evidence (MEASURED-PHYS guest log, not verified case timing):
- Capture: /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/captures/20261022T113348Z_probe_s1/
- Uploaded ROM SHA-256: abd871c88aad6936fecfa757df7962bc9473c0b0d4174ec6f79365b17b0db758.
- Frozen SIM SHA-256: a90e538508673c21984dc2476b6f0ad2140be6e7d53b8c9f8de60657564fe545.
- Raw USB SHA-256: c7789ec04f79d05ed1c506ecda73d4b929d2daae1d3ae66439b8d991a5624b86.
- Guest line: T64GFX,ERROR,reason=first_bad_case_or_crc; DONE status=failed, records=0. Because cases are buffered until all complete, the failing case ID and failed subcheck were not emitted.
- VI snapshot MEASURED-PHYS: 13 fixed VI register readbacks match the installed libdragon NTSC preset, including control 00003202, origin 00100000, width 00000100, v_video 002501ff, x_scale 0000019a, y_scale 00000400. V_CURRENT 00000000 is dynamic and in range.
- Memory layout MEASURED-PHYS: heap 0004e000, stack 007ffd68, PI landing 00600000, onboard framebuffer 00100000, Pak framebuffer 00500000; source cart pointer b0040000. These are guest metadata, not performance timings.
- HOST-ANALYTIC ROM source inspection: 128 KiB at cart ROM offset 0x40000 is byte 0x5a repeated with CRC32 d090d3be, matching the exact oracle. This does **not** verify the guest's PI DMA destination, which is not reported in this capture.

## Frozen SIM, unscored

Historical CDB3 reference is 950.990 ms/token (MEASURED-PHYS, active single 256x240x16 framebuffer already included). Frozen VI-off prediction: -0.6714 ms/token (SIM) and absolute 950.3186 ms/token (SIM), interval [947.594, 953.0431] ms/token (SIM). No CDB3 VI-off MEASURED-PHYS run occurred. All physical residuals and all 18 graphics probe case scores are unavailable.

## Default-off builder regression (ANALYTIC/HOST only)

| Shape | SOL10 expected.json SHA-256, identical in default-off rebuild | Historical ROM SHA-256 | Default-off rebuilt ROM SHA-256 |
|---|---|---|---|
| g3l2 | bfd6c55dc5cc7e72e8cf861511fd7f27ff90199efa113fa0693515c47a4ae978 | 24d2981a2cc1541bb2c1e700fa9f4107fe5f7d8a3fbad44455e180a589ca2d50 | 419077bc79d32087a4a10221bde05c3723342d824605bf1976cc1be99f91c4c4 |
| g4l2 | c044027c84ae9343801c488c4f90e36e1a264bc72c3689c441446befad53011d | 2bb407118845337915a3687eada5876024f63c5da035689c71f17f3bc150f3aa | e2e5afed1a803a13cf527ad636f722680406737b0376effd5bc5772b61f9d479 |
| g5l2 real | 559efd8969de7d1a1e4db0060c71f0e25809f8d2559441be0609ff0c4f131b39 | e8319b67a31d13c5384c2ba6a68fcadfaa5d251c16d6ba1afbe072f3cd78dc5c | c107916ecfb1c785268d5f61f1a8f22301a5a9e0abd400c7c8b7a137202b4887 |

All three expected.json and all checked staged model assets were byte-identical to the SOL10 originals (ANALYTIC/HOST). The VI-off g5l2 expected.json also matches default-off (ANALYTIC/HOST); its ROM SHA-256 is 54d57ee45722383f23d191d5111797c685e0e05663f203f4df8aef78593afc29 (HOST-BUILD; NOT uploaded). **The stronger ROM binary identity condition is NOT satisfied:** the rebuilt default-off ROM differs from the historical ROM at many offsets beyond the ROM_BUILD_ID string, despite identical model assets. Linker image offsets and DFS placement differ; no proof of unchanged executable bytes is claimed.

Build comparison manifest: /Volumes/NVM/Tensor64-Private/working/graphics_interleave_probe/vi_off_host_comparison_v1.json. HOST tests passed: 23/23 simulator/verifier, 15/15 probe/oracle, 4/4 VI-flag, 3/3 runner. The diagnostic ROM recompiled after the failure has SHA-256 b0dc39c6e89a1b1df3e481af01c109c0aa070cf11b871c041ac74c2894bab9bb (HOST-BUILD, untested physically). Case IDs remain exactly the original frozen 18; no new prediction file was necessary.

## Failure diagnosis and gates

The first case-integrity gate failed, but the guest did not record which condition: timing-window completion, destination PI CRC, framebuffer CRC, write-region CRC, PI/FB sentinels, VI restore, or RI unchanged. No causal conclusion is justified. The diagnostic ROM now emits failing id/rep, expected/actual CRCs, sentinel flags, VI/RI flags and ticks before fail-fast parking; it has **not** been uploaded. Raw failure artifacts remain private.

Stop rule respected: no second probe run, no CDB3 VI-off run. Future console work requires a new owner handoff, fresh main/agent guards, new reservation and sc64_session, with one bounded diagnostic run first. The user reviews/merges; agent branch/worktree stay in place; never push.
