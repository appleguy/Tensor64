# SOL11 source-contract audit: stopped

**State: INPUT REQUIRED.** Explicit stop condition triggered before implementation, frozen predictions, or any console operation.

## Verified contradictions

1. **Lookup-row precision/format.** The brief defines eight **INT4** rows of 64 elements, already present after SD read. The referenced, actual Engram v2 exporter instead hardcodes `TABLE_BITS = 8`, `ROW_BYTES = 66`, and writes **64 signed INT8 bytes plus a big-endian FP16 scale** per row. See `experiments/t64_quality/export_engram_v2.py:4-17, 33-45, 95-112, 155-166`. `experiments/t64_quality/engram_v2.py:124-126` defaults to `table_bits=8`; `:162-165` applies the selected row fake-quant precision only when `qat=True`. An INT4 unpacker would not correctly consume the specified exported bytes.

2. **Projection precision/deployment semantics.** The brief calls the real Wk and Wv two **INT4** 512x512 matrices and says `_fq4` is the deployed precision. Actual `EngramV2.forward` at `engram_v2.py:167-170` applies `_fq4` to projection weights only **when `qat=True`**; otherwise the full weights are used. The cited exporter `export_engram_v2.py:176-200` serializes both full 512x512 projection weights as **big-endian FP32**, without INT4 packing or weight scales. Consequently the deployed-byte contract for an RSP INT4 GEMV does not yet exist in that exporter.

## Cross-check, not a contradiction

`benchmarks/n64/heldout_x5_v6/x5v6_main.c:525-547` confirms the stand-in performs eight row decodes, quantization, one RSP INT4 GEMV, and discards its output. `docs/research_notes/2026-10-19_probe_rom1a_physical_results_v1.md:21-55` reports **129.4 MMAC/s MEASURED-PHYS** for a 512x512 grouped INT4 case, but does not establish correctness or timing for the currently exported Engram v2 matrices. That physical result must not be promoted into proof of the unimplemented two-matrix forward.

## Single decision required

Choose the authoritative **deployed-byte and fixed-point arithmetic contract**:

1. **Recommended for SOL11's intended RSP benchmark:** create/identify an INT4 lookup-row exporter and a separately INT4-packed Wk/Wv export with explicit per-row scales, activation quantization, dot accumulation, RMSNorm, sigmoid, rescaling/rounding and residual-update semantics, then authorize benchmarking that *new* contract; or
2. implement exactly the **existing INT8 rows + FP32 Wk/Wv** exporter, accepting that it is not the requested two-INT4-GEMV measurement.

The bit-exact host oracle and probability of host/console agreement are undefined until a shared integer/fixed-point reference contract is selected. No numeric predictions were frozen because doing so would violate the explicit stop-on-contradiction instruction.

**Work performed:** read-only source inspection. **No files in Git repositories modified; no console operations; no commits.** This report is the sole task artifact apart from the result JSON.

STATUS: CONTINUE