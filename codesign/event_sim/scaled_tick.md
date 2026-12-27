# One-token Tick schedules for S1 and S2

Run from the repository root with ONNX, NetworkX, NumPy and optionally OR-Tools.
The trace directory must already exist.

```sh
python -m codesign.event_sim.scaled_tick --contexts 128 384 512 --solver-seconds 1 --trace-dir . > budgets.json
python -m unittest codesign.event_sim.test_scaled_tick
```

This is a warm decode experiment, labeled **SIM-UNVALIDATED**. No weights are read.
See the [December 2026 SLM study](https://studio.scottgoodson.com:15003/t64/reports/slm-study-20261226/index.html#tick)
for the results and intended use.

## Model and schedule

1. `scaled_graph` describes one cached decode call with ordinary ONNX projections and named stateful operators. The compact descriptors encode topology and shapes. They do not implement the operators or import arbitrary training checkpoints.
2. `projection_tick.lower` accepts Keras and ONNX graphs. A caller can break an operator into serial resource stages, fence a weight fetch on any address-producing ancestor, pin a shared weight once, and select contiguous circular staging or the original two buffers. Missing prices stay visible. The S1/S2 adapter rejects unpriced operators. Existing N1 planning remains independent.
3. The S2 rank inputs delimit the three matrices per selected expert. The DMA for each waits for the actual router. The shared branch can proceed without IDs. All eight expert bundles per routed layer occupy cartridge space, while two transfer. Neither frequency nor speculative prediction affects this cart-only plan.
4. Each W4 slab contains whole groups of output tiles. Each W8 band occupies 66,048 bytes. One ordered DMA stream reserves unsplit contiguous space until the final reader releases it. All overlapped older readers must release before overwrite, even on wrap. The eight small lexical reads and embedding gather use separate scratch in the working allowance. RDRAM includes runtime, working and display allowances, FP32 small tensors, histories, the selected staging area and optional tied table. Cart includes the table once, all experts, lexical rows, small tensors and a 1 MiB program allowance.
5. Tick searches two 128 KiB banks and 256, 512, 1024, 2048 and 3072 KiB rings, with and without a resident vocabulary. It excludes layouts over 8 MiB and rejects images over 64 MiB. Ties favor less memory. The solver refines the fastest list schedule with placement and DMA order fixed. An [OR-Tools solution hint](https://github.com/google/or-tools/blob/stable/ortools/sat/samples/solution_hinting_sample_sat.py) supplies that schedule. Tick replays any solver solution. Only an optimal solver status proves the fixed case. Unknown leaves the list schedule intact. The reported lower bound applies to the chosen layout.
6. Perfetto traces record named phases, task IDs and dependencies. Each projection DMA records source-relative offset, destination ring offset, byte count, last reader and address fence. Expert names designate ranks. A runtime still has to resolve their selected IDs to physical addresses.

## Pricing and interpretation

The 49.33 MB/s PI slope, 1.612 µs setup and 120.662/65 MMAC/s W4/W8 rates follow `projection_tick`. QK/AV use 14.804/18.102 MMAC/s. The split QK → CPU softmax → AV path respects the actual local and global spans. CPU pricing borrows the Pyra-50M vector costs from `pyralm_tick`. The norm and filter split, router, residual, history, lookup and lexical costs are engineering estimates. The S2 gate join charges the complete CPU mixer once at the high end of `gdn2_tick.cost`, including convolution, gate, FP32 matrix traffic and output. Its low-end sensitivity reruns the same placement. Gating the whole mixer on the output gate is conservative.

The 80% service cases stretch the relevant PI or RSP tasks by 25% at the chosen release times. They are sensitivity tests, not probability intervals. There is no calibrated joint RDRAM arbitration, cache or display model here. Cold start, prefill, SD, tokenizer/rendering and real quantized quality remain separate. Validate the 512-input projection stream with interleaved attention and live PI reads before extrapolating a full console speed.

Author · tensor64-lead (Codex GPT-6) · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-half-061.1
