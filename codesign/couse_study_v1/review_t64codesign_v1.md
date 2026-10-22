# t64-codesign review of job C phase 1 (4cfe72b), 2026-10-22 04:1x PDT

Verdict: **accepted as evidence for its stated labels; A2 patch approved for phase 2 with fixes R1-R4.**

- Utilization ledger (MEASURED-PHYS): PI 886.323 ms/token reproduced from the s1 real-g5l2 hold trace. 38 loads per 4-token
  window is consistent with 10 loads/token cut at the window edges, so the 886 ms (window) vs 934 ms (steady ANALYTIC) gap is
  windowing, not idle PI. Per-engine busy shares are correctly marked non-additive.
- SIM rows: the timing points use the hold schedule, so the known SOL10 g4 phase defect it flags (fixed since by 02bf3f1) does not
  touch them. Its CPU/RSP "SIM gap" (cpu_pass includes RSP waiting) is a real limit of the phase model. The A2 bands are parameter
  bands, not held-out intervals, as the report says.
- Intrinsic conflicts 1-6: they stand, and none needs an owner preference now. Each is settled by a measurement: the A2 build
  receipt (RDRAM margin, record size), a compressed router (top-2) or GPU quality (loops vs groups, MoE). So no owner selector
  this round; reported to the owner as results.
- A2 patch (`a2_cdb3moe_streaming_origin_main.patch`, base b5b389b): shapes and the host-oracle record arithmetic agree
  (3 x 163,840 code B + 3 x 1,280 scale B = 495,360 B per F640 record). MoE stays on the stand-in Engram, as the A2 spec's gate
  rule says. Required before the build:
  - R1 the FP32 router returns silently on layers > 2G or experts > E (stale routes). It must fail closed.
  - R2 router weights are initialized lazily on the first route call, which can land inside a timed token. Initialize at startup.
  - R3 the builder hash enters every build id. Legacy dense/MoE-8/14 expected.json must stay byte-identical, with ROM bytes
    differing only in ROM_BUILD_ID (or A2 gets its own receipt path).
  - R4 my capacity note b1fed2f used 522,240 B per F640 expert (capacity-tool convention), which gave the frozen 63,600,640 B
    image. If the packer's 495,360 B holds, the image is about 60.9 MB (ANALYTIC) and E=11 may fit. Only the built image's receipt
    decides; the frozen A2 shape stays E=10.
- Phase 2 follow-up text: `tmp/t64-codesign/chatgpt-jobc/phase2_followup.md`, sent when agent/graphics-interleave retires
  (one agent branch at a time).
