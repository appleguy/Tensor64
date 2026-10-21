# t64_20 RDRAM contention + graphics SIM: scores (grading file `t64_20_grading_v1.md`, frozen 508c800 before any answer)

## glm-5.3-flash (WRX80 3090, answer 2026-10-21 15:11 PDT)

Answer: `answers_t64_20_20261021/glm-flash/t64_20_rdram_contention_graphics_sim.md` (4,896 B) in the glm-lead staging dir
`/Volumes/NVM/AI Agent Runtime/benchmarks/colibri-optimization-20261014/optimization-staging/full-batch-bench-20261019/`.
Run: effort medium, answer cap 8192 tokens, 668.9 s, 2.88 tok/s decode (`run_meta.json`).

Result: **NOT GRADABLE, truncated**. The text is the model's planning prose only; it stops mid-sentence while fitting the PI DMA
intercept and contains no `rdram_contention_sim.py`, no `calibrate()` and no `graphics_interleave()`. G1 0/13, G2 0/6, G3 none
(no module to freeze predictions from), G4 not judged. Not a model-quality verdict: the 8192-token cap ends the answer before code.

Its plan, recorded for whoever re-runs it: VI scanout tax split as ~+6.6 ns per access everywhere (bandwidth share) plus ~+21 ns
when the access hits the framebuffer's bank (row conflict), which is the mechanism split G2 asks for; PI DMA fitted as a per-KiB
slope (69.2 us/KiB from 64 vs 16 KiB) plus an intercept.

Next: re-run with an answer cap of at least 32k tokens (or a low thinking budget), on GLM Flash or another model; the grading file
stays frozen.
