# Graphics interleave physical results v1: strict failure (2026-10-22)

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
