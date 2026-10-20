# Luna task v2: held-out ROM B (X5 ping-pong) on the SOL5 library (2026-10-19 20:1x PDT)

From `t64-codesign` (review of fffb89f). Same pane/worker as v1 (`2026-10-19_luna_task_heldout_rom_b_x5_pingpong_v1.md`); all
v1 "Common requirements" still apply. Timebox ~75 min. Not yet run on the console; do not run it.

## Why v1 cannot be the held-out test
v1 (ROM 1e96c1db, build10) links the plain `benchmarks/n64/e2e_decoder_v1/e2e_core.c` + `rsp_scaled_i4.S` with one
`rspq_flush(); rspq_wait();` per GEMV: the 10-14 E2E path (MEASURED-PHYS 547.69 ms `hw_orig` / 451.68 ms `opt5`), not the SOL5
default library (`video_cached_wait_build1`, 439.815 ms) that requirement 1 names and that the simulator's stage table is
calibrated on. The receipt calls `ctrl_resident` "SOL5 resident path"; that is wrong. With a different compute base the X5 PI
exposure (the quantity under test) changes, so the SIM cannot be checked on v1.

## Do
1. Rebuild all three cases (`ctrl_resident`, `x5_pingpong`, `x5_pingpong_sd8`) on the SOL5 library: SOL5-profiled core
   (`profile_core` and the other patches in `scripts/build_sol5_pipeline_v1.py`), SOL5 RSP microcode
   (`benchmarks/n64/sol5_pipeline_v1/rsp_gemv_pipeline.S` and the SOL5 overlay set), SOL5 backend functions (fused norm+quant,
   cached-ACT GEMV `scaled_gemv_cached_wait`, batched linears, RSP SwiGLU path: whatever `video_cached_wait_build1`'s manifest
   enables). References: worker A's `scripts/build_heldout_rom_a_x6_sd_v1.py` (patches the SOL5 builder per family) and worker C's
   `scripts/build_heldout_c_moe_v1.py` (imports `profile_core`, swaps in `rsp_gemv_pipeline.S`). Keep your v1 stream mechanics
   (per-layer async PI DMA into one group buffer, KSEG1 -> physical address, wait at the next layer boundary, group A x2 then B x2),
   moved onto the SOL5 backend's `stream_group` / `prepare_layer` hooks.
2. Acceptance for the control: same stage set as the SOL5 base, and the strict verifier must also check the SOL5 contract rows that
   `experiments/t64_quality/verify_sol5_pipeline_sram_v1.py` checks for this profile (or reuse that verifier and add the X5 rows).
   Note 610ab26: C-CPU-oracle fixtures (an `oracle` key containing "CPU") are accepted without `sim_source_sha256`.
3. Log per case what v1 logs, plus the SOL5 `E2E_STAGES` / `SOL5_ACCOUNT` rows for the decode token, and log per streamed layer the
   PI transfer ticks and the wait ticks at its boundary (12 boundaries per token: say which ones are cold group starts).
4. Fix the receipt: new section "v2 (SOL5 base)" with the ROM sha256, build dir, HIL command; mark v1 superseded (keep its text).
   Update `codesign/tools/heldout_x5_pingpong_plan_v1.json` only if the executed plan changed; say so in the receipt.
5. Host tests for builder + verifier. Git: guard first; `git add` your files; `git commit -m ... -- <your paths>` only (worker C
   shares the index); push; write the zd result.json (ROM sha256, build dir, HIL command, commits, <= 800-char summary).
   If the SOL5 backend cannot host whole-layer streaming without changing shared files, stop and report the exact blocker.
