# Sonnet task: held-out ROM C (MoE) v2 - expert gate/up GEMVs on the RSP (2026-10-19 20:3x PDT)

From `t64-codesign` (review of 123da15). Worker: Claude Sonnet, medium effort. Timebox ~40 min. Build + host tests only:
no console, cart, USB, serial or SD access (I run the physical run under the SC64 lock myself).

## Why
`benchmarks/n64/heldout_c_moe_v1/moe_contract.c` runs each expert's gate and up projections on the CPU kernel
(`expert_cpu_gemv` -> `t64_gemv_i4_q6`), while the expert down projection, and every shared-FFN GEMV, go through the RSP backend
(`be->gemv`). The simulator prices expert GEMVs at the streamed-bank RSP cost measured by the stream probe
(`benchmarks/n64/sol5_stream_ffn/main.c:127` times `sol5_knowledge(..., wide_rsp)`; `sol5_cpu_wide` is only its untimed check).
So v1 cannot test the simulator's MoE terms. (My original task wording "CPU stage path" was ambiguous; the fix is mine to ask.)

## Do
1. In `moe_contract.c`, replace the two `expert_cpu_gemv(&ew, ...)` / `expert_cpu_gemv(&eu, ...)` calls with
   `be->gemv(be->ctx ? be->ctx : s, &ew, &s->quant, s->q6)` and the same for `&eu`, keeping the existing quantize call before them
   and the stage accounting unchanged (same pattern as `do_linear` and the shared gate/up calls in the same file). Delete the then
   unused `expert_cpu_gemv`. Change nothing else in the ROM's behavior.
2. Check that each expert matrix in its RDRAM slot meets the RSP backend's preconditions (rows % 32 == 0, cols % 64 == 0,
   64-byte-aligned codes/scales, slot invalidated after the PI DMA before RSP use - `moe_wait` already invalidates). Say so in the
   receipt.
3. The host oracle is the CPU integer reference; the RSP GEMV is bit-exact to it (MEASURED-PHYS, SOL5), so oracle values should
   not change. Confirm by diffing the new `expected.json` results against `build_final4/expected.json`.
4. Commit the source change first (the builder refuses dirty sources), then rebuild with `scripts/build_heldout_c_moe_v1.py`
   into a NEW directory `/Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/build_v2_rsp` (do not touch build_final4).
   Run `T64_HELDOUT_C_MOE_BUILD=<new dir> python3 -m unittest experiments.t64_quality.test_heldout_c_moe_v1 -v`.
5. Add a section "v2 (expert gate/up on RSP)" to `docs/research_notes/2026-10-19_heldout_c_moe_build_receipt_v1.md`: ROM sha256,
   build dir, exact HIL command (`scripts/run_heldout_c_moe_v1_physical.py --build <new dir> --output
   /Volumes/NVM/Tensor64-Private/working/heldout_c_moe_v1/captures/<name>`), test output, oracle diff result. Mark v1 superseded.
6. Git: run `bash scripts/check_upstream_main_only.sh` first. Other agents share this checkout and its index: `git add` only your
   files and commit with `git commit -m "..." -- <your paths>` (never `git add -A`, never a bare `git commit`); push to main.
7. When finished or blocked, write the zd result.json the dispatcher names (fields: task_id, state, summary <= 800 chars,
   artifacts, questions, commits). If the RSP backend rejects the expert shapes or the oracle changes, stop and report exactly why.
