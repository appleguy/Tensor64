# Sonnet task: held-out ROMs fail fast + named failure steps; MoE SD init fix (2026-10-19 21:1x PDT)

From `t64-codesign`. Worker: Claude Sonnet, medium effort. Timebox ~45 min. Build + host tests only: no console, cart, USB,
serial or SD access (I run the physical runs under the SC64 lock myself).

## Evidence (MEASURED-PHYS 2026-10-19)
- X5 v2.1 (ROM 284059df, build `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build21_reps1_20261019`): ctrl_resident completed
  (128 passes, ~0.38 s/pass); then `x5_pingpong` failed within its first 16 passes. SRAM shows `ERROR,X5_CASE,case=x5_pingpong,rep=0`
  then `STATUS,heldout_x5_pingpong,failed` - no step named. USB showed only `SAVE_DMA_COMPLETE,RUN,seq=1`, so the runner waited until
  its budget expired (looked like a hang). Same outcome in the earlier v2 run (ROM 6e31230b).
- MoE v2.1 r1p2 (ROM 66d88da9, build `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v21_r1p2`): cases 0-2 of prompt 0
  completed (9 HM_ORACLE rows), then `STATUS,heldout_c_moe,failed` at case 3 = `if(c==3&&!sd_geometry_ok){if(!sd_geometry_check())goto
  failed;...}`. Prime suspect: `sd_geometry_check()` calls `cart_card_init()` WITHOUT `cart_init()` + `cart_type == CART_SC`, unlike
  the working ROM A path `benchmarks/n64/heldout_rom_a_x6_sd_v1/main.c:61-94` (`sd_read_only_init`, static aligned buffer, named
  ERROR lines). The runner took the failure-path `SAVE_DMA_COMPLETE,DONE` as completion; the verifier then failed.

## Do
1. Shared `benchmarks/n64/hardware_telemetry.c`: in `t64_hwtelemetry_logf`, also `debugf` any formatted line that starts with
   `ERROR,` or `STATUS,` (failure/completion only; nothing else changes). Both runners already fail fast on USB `ERROR,` lines and
   `STATUS,...,failed`. Add a source test.
2. MoE `benchmarks/n64/heldout_c_moe_v1/main.c`: replace `sd_geometry_check` with ROM A's sequence (`cart_init()` + `CART_SC` check,
   `cart_card_init()`, LBA0 read into a static 16-aligned buffer, `t64_sd_geometry_from_sector0`), each failure logging a named
   `ERROR,sd_...` line like ROM A. Run the SD check ONCE AT BOOT (before the case loop) when the build includes the SD case, so a
   failure arrives in seconds. Do not change any timed code or the oracle. Rebuild `--reps 1 --prompts 2` into
   `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v22_r1p2`; oracle rows must equal build_v21_r1p2's; host tests.
3. X5 `benchmarks/n64/heldout_x5_pingpong_v2/main.c`: give every `goto fail` / `return false` in `run_case`, `stream_group`,
   `stream_prepare_layer`, `load_core_directory`, `read_resident_x5`, `map_stream_layer` a named `ERROR,X5_STEP,step=<name>,...`
   line with the relevant values (e.g. group, layer, pass, prepare_visits, pending, pending_layer, prefill index i, rc). Failure paths
   only; the timed path must not change. Rebuild `--reps 1` into `/Volumes/NVM/Tensor64_work/heldout_x5_pingpong_build22_reps1_20261019`;
   oracle unchanged; host tests. If reading the code shows the actual bug (e.g. a precondition the patched SOL5 core's call order
   violates in prefill), describe it in the receipt with file:line, but do NOT fix it in this task - I decide after the named-step run.
4. Git: `bash scripts/check_upstream_main_only.sh` first; other agents share this checkout and index: `git add` only your files,
   `git commit -m "..." -- <paths>`, never `git add -A` or a bare commit; push to main. Commit sources before building (builders
   refuse dirty sources).
5. Receipts: append "v2.2 (named failure steps)" to `docs/research_notes/2026-10-19_heldout_x5_build_receipt_v1.md` and to
   `docs/research_notes/2026-10-19_heldout_c_moe_build_receipt_v1.md`: commit, ROM sha256, test output, oracle check, exact HIL command.
