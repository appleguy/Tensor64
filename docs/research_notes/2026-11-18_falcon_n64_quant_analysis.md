# Falcon-H1-Tiny-90M-Instruct on N64: quantization study (INCOMPLETE)

**Decision pending:** sensitivity and mixed-plan evaluations are running. Do not treat this provisional ranking or the safe baseline as a final console-format decision. Results: `/Volumes/NVM/Tensor64-Private/results/falcon-n64-quant/main/`; study driver `experiments/quant_sweep/falcon_n64.py`; results are host CPU numerical emulation, not console measurements. The task prohibits console and GPU use.

## Provisional ranking by KL

MEASURED-PC: 100 held-out teacher-forced examples, 64 calibration examples; PC agreement is mean positional generated-token agreement and exact count on 30 PC prompts, relative to FP32. FP32 bpb 1.2688. **Important:** teacher-forced scoring passes the full prompt+answer to the model without enforcing a 64-token context window; thus these quality numbers do not yet establish the requested 64-context result. PC generation caps total length at 64. No free-generation agreement on the 100-item set is recorded by this driver. KV/state are FP32 for the rows below; Tick prices FP16 KV instead, so the price is a different precision assumption. SIM-TICK figures are extrapolations, not timings measured on the console; sizes are the modeled matrices including the tied head, not a full packaged image.

| rank | body / head | bpb MEASURED-PC | KL MEASURED-PC | PC match / exact MEASURED-PC | weight bytes SIM-TICK | ms/token SIM-TICK |
|---:|---|---:|---:|---:|---:|---:|
| 1 | W16 row / W8 row | 1.2682 | 0.0016 | 0.851 / 21 | 165,281,792 | 11,169 |
| 2 | W8 g32 GPTQ / W8 row | 1.2669 | 0.0020 | 0.757 / 19 | 95,966,336 | 7,609 |
| 3 | W6 g32 GPTQ / W8 row | 1.2644 | 0.0245 | 0.445 / 6 | 77,411,456 | 6,656 |
| 4 | W4 g64 GPTQ + Hadamard / W8 row | 1.2858 | 0.1752 | 0.281 / 1 | 56,537,216 | pending corrected rotation price |
| 5 | companded W4 g32 RTN / W8 row | 1.3183 | 0.3940 | 0.243 / 1 | 58,856,576 | 5,703 lower bound; lookup unpriced |
| 6 | W4 g64 GPTQ / W8 row | 1.3187 | 0.5057 | 0.235 / 1 | 56,537,216 | 5,584 |
| 7 | W3 g32 GPTQ / W8 row | 1.5071 | 1.3982 | 0.097 / 0 | 49,579,136 | 5,226 |

Rank is KL only, not a composite optimization; mixed-plan candidates and full format grid remain outstanding. W8 g32 is the **provisional quality-safe baseline**, not a proven resident recommendation: its modeled weights exceed 64 MiB SC64 SDRAM, and SD streaming is not priced by the resident PI-floor model. W4 has materially poorer agreement and is not recommended as a uniform console format. Any resident mixed format must be measured before claiming it recovers W8 quality. Allocator budgets count the tied head; with the currently tested W2 g16 body and W8 row head, minimum modeled matrix weight storage is 3.9509 bpw, so the 3-bpw target is infeasible within that grid. Additional tokenizer, non-matrix parameters, state, buffers, and alignment reduce actual free space further.

## Root cause of int8 failure

The prior fake-quant scale calculation clamped to `1e-12` before casting to FP16. Extremely small Mamba `in_proj` rows then acquired a zero FP16 scale, yielding NaNs from division by zero and ultimately `<|pad|>` output. Flooring the scale to `2^-14` before FP16 conversion prevents that failure; see [the quant sweep analysis](2026-11-17_quant_sweep_monad_falcon.md#root-cause-of-the-falcon-int8_pc--int4_g64-nan) and `tests/test_quant_sweep_scale_floor.py`. The Mamba state parameters being FP32 was not the cause.

## Kernel sketch and remaining validation

Candidate W8 row: DMA separately aligned packed signed-byte weights and scales; LPV places signed bytes in vector lanes, multiply with quantized activation lanes, accumulate in the RSP 48-bit accumulator, recover the selected accumulator slices and apply scales. Exact shift, saturation, rounding, scale representation, tiling, and DMA schedule must match the numerical contract in `rsp_numerics.py` and be verified on real hardware. This is a sketch, not a measured implementation. A mixed W4/W8 kernel additionally needs separately aligned scale arrays and nibble unpack, format dispatch, and outlier handling.

Open: complete and validate one-block W2/W3/W4 sensitivity and mixed allocations; score both prompt sets and generation metrics at the requested context; establish Mamba state and KV precision; account for all image bytes and SD streaming; correct/recompute Hadamard price; compare actual console RSP operations and timing only after authorized console validation. Companded lookup and all non-anchored kernel prices are unvalidated extrapolations. Nonlinearities and portions of recurrent state in this emulator are not a complete RSP execution model.
