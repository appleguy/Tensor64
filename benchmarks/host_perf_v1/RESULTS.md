# Host kernel profile — M2 Ultra

**HOST / synthetic microbenchmark.** The native build passed bitwise comparison on 100 deterministic randomized input cases at each geometry. The largest measured call is the output head, whose time is almost entirely its INT4 GEMV. This is not a full decode profile or an N64 timing. No checkpoint data was used.

| Kernel call | 8K baseline µs | 8K native µs | Speedup | 16K baseline µs | 16K native µs | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `t64_norm_quant` | 1.281 | 1.195 | 1.07× | 1.428 | 1.366 | 1.05× |
| `t64_gemv_i4_q6_checked` (head matrix) | 5,143.333 | 3,883.333 | 1.32× | 2,690.333 | 2,034.667 | 1.32× |
| router logits **and** softmax | 18.170 | 18.090 | 1.00× | 20.450 | 20.490 | 1.00× |
| `t64_head_stage_b` (full logits + argmax) | 5,149.667 | 3,931.667 | 1.31× | 2,775.333 | 2,086.000 | 1.33× |

Speedup is baseline median / native median. The head row includes the GEMV row; do not add them. Nine timed samples after one warmup, each averaging 1,000 norm calls, 100 router calls, or three GEMV/head calls; single-threaded C calls through `dlopen`, excluding Python and data preparation. Baseline then native were measured sequentially on a shared, unpinned host, so small differences and variation between identical norm/router geometries should not be interpreted as meaningful. Native head sample ranges were 3,914–4,058 µs (8K) and 2,079–2,141 µs (16K). Run-specific full sample summaries are generated in ignored `build/measurements.txt`.

## Workload and correctness

8K uses a dense 8,192 × 512 output matrix, 512-wide norm and a 10 × 512 router, as in `scripts/export_cdb3_x5v6_v1.py`. 16K uses a 16,384 × 128 output matrix for the second stage of the rank-128 head, the same norm and router dimensions, as in `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json`. The 16K stage-A 128 × 512 projection and the many body GEMVs are not timed here. The randomized matrix is initialized once per shape and a random code byte is changed per case; activation, gamma and router weights vary each case. Inputs are synthetic, finite and within the successful checked path; invalid inputs, extreme ranges, arbitrary dimensions, and complete model output are not covered.

For each case, both builds returned success and matched byte-for-byte in norm output, quantized activations, group sums, scale and width; Q6 GEMV scores; router logits, probabilities, selected expert and gate; and full head logits and selected token. The head consumes the first 128 or 512 values of the randomized quantized activation and shares its scale; it is a valid kernel input, not a simulated end-to-end model state. This verifies these sampled cases, not universal bit equivalence.

## Build and evidence

Apple M2 Ultra, macOS 27.0.1 arm64, 24 physical/logical cores (16 performance, 8 efficiency); Apple clang 21.0.0. `sysctl` reports AdvSIMD, DotProd, BF16 and I8MM. Baseline reconstructs the existing `benchmarks/n64/kernels/test_student_v1_graph.py` qualified primitive build: `-std=c11 -O2 -ffp-contract=off -fno-fast-math -dynamiclib`; the head source is additionally linked for this benchmark. Candidate uses the same contract flags with `-O3 -mcpu=apple-m2`. These are independent builds of the same unmodified current kernel sources, not a pre-existing binary comparison. Neither uses fast math or fused FP contraction.

`clang -###` recorded the actual driver expansion in `build/native-compiler-command.txt`: `-O3`, `-ffp-contract=off`, target CPU `apple-a15` (Apple clang's lowering of `apple-m2`), and target features including `+v8.6a`, `+neon`, `+dotprod`, `+bf16`, and `+i8mm`. `otool -hv` reports a single `ARM64` `DYLIB` Mach-O; `otool -tvV` shows ARM64 instructions including `fmul.4s` and scalar `fadd` in the norm code. Disassembly demonstrates the emitted architecture/instructions, while the driver transcript establishes the requested/effective target flags; the Mach-O does not itself encode a complete compiler flag record. Feature availability does not mean every listed extension was used.

Reproduce from the repository root with `zsh -f benchmarks/host_perf_v1/run.sh`. It builds only under the ignored `build/` directory and regenerates the compiler transcript, Mach-O header, disassembly and measurements. The C harness and exact commands are alongside this report. Source and live machine load can change, so reruns need not reproduce these timings exactly.
