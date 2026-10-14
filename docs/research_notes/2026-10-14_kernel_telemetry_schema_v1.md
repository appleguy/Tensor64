# Kernel Telemetry Schema v1 (2026-10-14)

Coordinated schema for Tensor64 durable kernel benchmarks, simulator ingestion (`codesign/tensor64_codesign/telemetry.py`, `codesign/tools/e2e_stage_model_v1.py`), and end-to-end decoder instrumentation.

## 1. Objectives and Principles
1. **Simulator-Ingestible:** Every telemetry row is a machine-readable ASCII line prefixed with `T64BENCH,` and structured as key-value pairs (`key=value`) following the repository's established telemetry protocol.
2. **Dual-Scope Support:**
   - **Microbenchmark Scope (`KERNEL_BENCH`):** Isolates individual primitives across swept production shapes (e.g. 512x512, 1024x512, 512x1024, 8192x512).
   - **Composed Decoder Scope (`E2E_STAGES`):** Full end-to-end multi-layer/multi-loop per-token execution traces.
3. **Hardware Ground Truth:** Ticks are measured directly via CP0 Count (nominal 46.875 MHz; calibrated ppm stored in receipt).
4. **Bit-Exact Numerical Verification:** Every row records an execution status and an output CRC32 against the host reference.

---

## 2. Kernel Microbenchmark Schema: `T64BENCH,KERNEL_BENCH`

Microbenchmark ROMs log one row per shape / configuration tested:

```text
T64BENCH,KERNEL_BENCH,kernel=<name>,variant=<variant>,rows=<R>,cols=<C>,k_dim=<K>,heads=<H>,ctx=<N>,macs=<M>,bytes_in=<Bin>,bytes_out=<Bout>,reps=<Reps>,total_ticks=<Ticks>,ticks_per_call=<AvgTicks>,mmac_per_sec=<MMACs>,crc32=<CRC32>,status=<STATUS>
```

### Field Definitions

| Field | Type | Description |
|---|---|---|
| `kernel` | string | Canonical kernel name (`gemv_i4`, `norm_quant`, `swiglu`, `rope`, `attn_gqa`, `head_argmax`, `kv_store`). |
| `variant` | string | Implementation variant (`c_ref`, `rsp_v1`, `rsp_fused`, `rsp_pipeline`). |
| `rows` | uint32 | Number of output rows (or vector length). |
| `cols` | uint32 | Number of input columns / reduction dimension. |
| `k_dim` | uint32 | Head dimension or tile depth (e.g., 64). |
| `heads` | uint32 | Head count (e.g. Q=8, KV=2). |
| `ctx` | uint32 | Context length / sequence position (e.g. 1..128). |
| `macs` | uint64 | Total multiply-accumulate operations in the kernel call. |
| `bytes_in` | uint32 | Total bytes transferred into DMEM or read by CPU (weights, scales, activations). |
| `bytes_out` | uint32 | Total bytes written back to RDRAM. |
| `reps` | uint32 | Repetition count inside the timed block. |
| `total_ticks` | uint64 | Total elapsed CP0 Count ticks across all repetitions. |
| `ticks_per_call` | uint64 | `total_ticks / reps`. |
| `mmac_per_sec` | float | Sustained MMAC/s at nominal 46.875 MHz: `(macs * 46.875) / ticks_per_call`. |
| `crc32` | hex8 | CRC32 of raw output memory buffer (little-endian floats or signed integers as specified by kernel contract). |
| `status` | string | `PASS` if bit-exact vs reference oracle; `FAIL` if divergent. |

---

## 3. End-to-End Decoder Stage Schema: `T64BENCH,E2E_STAGES`

The end-to-end decoder logs stage breakdowns per prompt and generation phase:

```text
T64BENCH,E2E_STAGES,p=<prompt_idx>,scope=<prefill|decode>,tokens=<token_count>,embed=<t>,norm=<t>,quant=<t>,gemv=<t>,epilogue=<t>,rope=<t>,kvstore=<t>,aquant=<t>,akey=<t>,asoft=<t>,aval=<t>,afin=<t>,act=<t>,head=<t>,argmax=<t>
```

### Stage Mapping & Ingestion

| Stage Name | Canonical Description | Primary Primitive Ingested by Simulator |
|---|---|---|
| `embed` | Token embedding lookup & scale | Constant / memory read |
| `norm` | RMSNorm (layer & attention) | `CPU_RMSNORM` or fused `RSP_NORM_QUANT` |
| `quant` | Dynamic INT16 activation quantization | `CPU_ACTIVATION_QUANTIZATION` or fused |
| `gemv` | INT4 weight x INT16 activation GEMV | `RSP_GEMV_CHUNK` (calibrated affine cost per MAC + row) |
| `epilogue` | Scale multiplication & Q6 unpacking | `CPU_AFFINE_EPILOGUE` (or fused into GEMV) |
| `rope` | Rotary position embedding | `RSP_ROPE` or `CPU_ROPE` per head |
| `kvstore` | Per-token INT8 KV cache store | `RSP_KV_STORE` |
| `aquant` | Query code quantization | `CPU_AQUANT` (or fused into attention) |
| `akey` | Q · K^T attention dot products | `RSP_KEY_DOTS` |
| `asoft` | Softmax across active context | `CPU_SOFTMAX` (alpha + beta*ctx) or `RSP_SOFTMAX` |
| `aval` | Attention probabilities · V | `RSP_VAL_DOTS` |
| `afin` | Attention output projection scaling | `CPU_AFIN` |
| `act` | SwiGLU activation + residual addition | `CPU_SWIGLU` + `CPU_RESIDUAL` or fused RSP |
| `head` | 8192-vocab projection GEMV | Scaled GEMV at VOCAB shape |
| `argmax` | Greedy logit argmax selection | `CPU_ARGMAX` or fused `RSP_HEAD_ARGMAX` |

---

## 4. Ingestion Compatibility Note

In `codesign/tools/e2e_stage_model_v1.py`:
- Stage times in `E2E_STAGES` are converted directly to ms via `ticks / 46875.0`.
- Microbenchmark rows `KERNEL_BENCH` feed directly into per-primitive regression models `calibrate()`, updating `gemv_ms_per_mac_A`, `gemv_ms_per_row_B`, and stage-specific per-call or per-element coefficients.
- All log lines are strictly backward-compatible with `extract_hardware_telemetry.py` and `verify_e2e_physical_sram_v1.py`.
