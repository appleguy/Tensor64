# A2 CDB3-MoE: physical evidence and frozen SIM comparison (2026-10-22)

**Status: first physical session complete; remaining 8 sessions pending.** All units and evidence types are explicit below. Raw captures stay private. Agent branch `agent/a2-cdb3moe`, no push.

## Frozen source and host-build gates

- R3 **HOST-BUILD PASS** against current main (529d2b2) for five legacy shape pairs with equal-length paths. All `expected.json` files were byte-identical; ROM byte differences were solely permitted embedded paths and build IDs, classified by `scripts/check_graphics_vi_off_builds_v1.py:classify_binary_rom`. Differing bytes/ranges per shape (HOST-BUILD): stand-in dense g3l2 **50/36**, g4l2 **52/35**, real g5l2 **56/39**, MoE-8 **72/19**, MoE-14 **72/19**. Full hashes and classified ROM ranges in `docs/research_notes/2026-10-22_a2_cdb3moe_r3_legacy_compare_v1.json`.
- Same-generation stand-in dense D, `--builds g5l2 --moe-e 0`: ROM **HOST-BUILD 16,400,384 B**, SHA-256 `fab2144e8a5d5e0dd15a8622c2c98569ec21674601e27f5a3077aca7c10faf4c`; build `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/build_d_r3/g5l2`. **No dense physical run yet.**
- A2 P1 synthetic-route E10 S704 F640: ROM **HOST-BUILD 60,997,632 B**, SHA-256 `db77a20337af023856d9f85a159f4068a12e9f398a170c3eac9aa64044ef1b2a`; build `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/build_p1_r3fixed/g5l2`.
- A2 P2 FP32-route E10 S704 F640: ROM **HOST-BUILD 60,997,632 B**, SHA-256 `346d77602a3bb3e7e900588b4ca89373d62d206b0f32d2f2a49943e63d090218`; build `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/build_p2_r3fixed/g5l2`. P2 **not run physically**.
- R4 expert payload **HOST-BUILD 495,360 B per expert**; cart spare after E10 **ANALYTIC 6,111,232 B**, theoretical E11 spare **ANALYTIC 1,157,632 B**. Frozen shape remains E10.
- Both A2 variants passed four-token host oracle and I-cache alias/hotset audits. **HOST-BUILD** RDRAM estimates: P1 7,274,592 B, P2 7,479,392 B. These are *not* the physical RDRAM high-water.

## Round 1, P1, attempt 2 (MEASURED-PHYS, strict PASS)

Raw capture: `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/r1_p1_attempt2`.
Capture `strict.json` SHA-256: `0615886afe2ed3a9e2d5d2bfc13771d77566c4275eb3c5685735726906174918`.
ROM hash: `db77a20337af023856d9f85a159f4068a12e9f398a170c3eac9aa64044ef1b2a`. Host reservation `chatgpt-fbea`. SC64 session teardown confirmed park ROM upload; reservation released and device lock free.

| Case | MEASURED-PHYS trace wall period, ms/token (four-token window divided by four) | MEASURED-PHYS SRAM decoded ms/token (separate metric) | MEASURED-PHYS RDRAM high-water, B |
|---|---:|---:|---:|
| `p5_steady` | 936.426 | 933.364 | 7,924,104 |
| `p5_sd8_hold_steady` | 955.628 | 953.509 | 7,924,104 |
| `p5_sd8_sched_steady` | 946.100 | 943.744 | 7,924,104 |

Each case: **MEASURED-PHYS strict PASS**, guest error list empty; all four timed tokens checked against host token IDs and logits CRC32 by the strict verifier. Trace contained four TOKEN_BEG and four TOKEN_END, and 38 PI_ISSUE plus 39 PI_COMPLETE events in the four-token window (PI transfers crossing the trace boundary account for the discrepancy with the whole-session plan). **MEASURED-PHYS** max PI in flight = 1, no SD/PI overlap, no dropped events according to the strict verifier. The full 128-token receipt checks 2 expert/shared PI transfers per physical layer load (2 x 10 x 128 = 2560 **ANALYTIC** transfers, corroborated by the strict plan). Exact per-layer routing indices are **not exported as independent guest telemetry**; the four-token oracle confirms output equivalence but is not independent route-index logging.

All three cases' **MEASURED-PHYS** high-water 7,924,104 B is **433,124 B below** the 8,357,228 B owner stretch limit (**ANALYTIC subtraction of MEASURED-PHYS bytes**).

### P1 frozen SIM, no refitting

Frozen A2 SIM from 8dffd75 / 4cfe72b, `p5_sd8_hold_steady`: **SIM 956.516 ms/token**, uncertainty band **SIM [955.316, 958.516] ms/token**. Measured **MEASURED-PHYS 955.628 ms/token**, within band; residual **ANALYTIC -0.888 ms/token**. Do not compare SRAM timing to this trace prediction.

P2 **SIM 958.90 [957.02, 962.61] ms/token** has not been physically tested. Frozen paired predictions **SIM**: P1−D +2.56, P2−D +4.94, P2−P1 +2.38 ms/token. None can be scored yet because D and P2 have zero matched physical sessions. `p5_steady` and `p5_sd8_sched_steady` have no frozen A2 prediction in the required scoring protocol and are presented as **MEASURED-PHYS only** above.

## Run status and next work

- r1 P1: **MEASURED-PHYS PASS** (attempt 2). An earlier attempt failed the host-side main-only guard without upload, and its raw receipt remains under `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/r1_p1`. The second attempt succeeded after setting the isolated-worktree guard variables and linking the existing canonical `dist` host tooling into the worktree (no canonical write).
- r1 P2, D; r2 P2, D, P1; r3 D, P1, P2: **NOT RUN**. The remaining **8** console sessions are the next explicit milestone. Honor one >=60-second gap between sessions, reservation `--who chatgpt-fbea`, `sc64_session`, capture/create-only directories, stop on hang, park/release each session. Re-evaluate origin/main and rebase if it moves before resuming. Do not push.
