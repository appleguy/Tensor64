# t64_19 SC64 FPGA + cart-side SIM: scores (grading file `t64_19_grading_v1.md`, frozen 4da0632 before any answer)

Checked 2026-10-21 23:0x PDT in the glm-lead staging dir
`/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/optimization-staging/full-batch-bench-20261019/answers_t64_19_20261021/`.

- **DeepSeek V4.1 Flash (agentic): NO ANSWER YET.** `dsv41-flash-agentic/` holds only `TASK.md` (1,455 B, 13:46 PDT, the task
  glm-lead wrote); no module, no `calibrate()`, no run metadata. Nothing to run, so G1-G4 are not scored.
- **GLM-5.3 Flash / Full: NO ANSWER YET** (no run directory).

Blocked on: glm-lead (WRX80 model windows). Next: re-run as a plain prompt with an answer cap >= 32k tokens (the agentic setup
produced nothing in 9 h). H5 (BRAM-integrated CDB3 ms/token) now has a MEASURED-PHYS reference: SD->BRAM lookahead 1658.7 vs
951.1 ms/token (ledger 2026-10-21 17:1x, note `2026-10-21_cdb3_sd_bram_physical_results_v1.md`); the grading file is unchanged.

Provenance: recorded in **65b6b6e** (2026-10-21 23:0x PDT); grading file frozen in **4da0632** before any answer (SHA256SUMS OK).
