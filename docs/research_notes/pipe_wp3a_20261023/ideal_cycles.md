# Pipe WP3a: symbolic ideal cycles and measured-stage comparison

> **INVALIDATED AS A DURATION (second grade, 2026-10-23 PDT; see GRADE2_DISPOSITIONS.md).** The 202-cycle row, 4,141,920 cycles, 44.18048 ms and the 53.85% ratio are an arithmetic what-if only and must not feed Pipe or Tick as cycles or as an explained fraction. Verified errors in the row: one compare per scan row, not two (objdump line 443); the quantize divide counts its dependent-result interlock twice; the x0.125 score multiply and the exp-scale multiply have a power-of-two operand and take the vendor-documented short path. The original text below is kept unchanged.


The inventory is for the captured fv3_r1 `attention()` softmax path. The comparison anchor is **MEASURED-PHYS 82.043 ms** for CPU `asoft` in fv3_r1 token 3, as reproduced in [`2026-10-22_pipe_wp0_v2_review.md`](../2026-10-22_pipe_wp0_v2_review.md). The CPU clock used for conversion is **ANALYTIC 93.75 MHz**, per the assigned task. The stage value is treated as a fixed observed anchor; no parameter is fit to it.

## Symbolic total

For each in-scope basic block `b` in `inventory.json`, define

```text
C_b = Σ latency_nonFPU(op_i) for each non-FPU instruction in b
    + Σ latency(op_i) for each FPU instruction in b
    + D_b
    + U_b
C_ideal(n) = Σ_b [trips_b(n) × C_b]
```

`latency(op)` and the dependent-result term `D_b` use NEC VR4300 User's Manual §7.5.6, pp. 230–233: `ADD.S`/`SUB.S=3`, `MUL.S=5`, `DIV.S=29`, `C.cond.S=1`, `CVT.S.W=5`, plus one PClock when the result has a dependent consumer. All are **ANALYTIC** manual latencies. Unlisted CPU/FPU instructions use one PClock (p. 232); `LWC1`/`LDC1` have a one-PClock base plus a one-PClock immediate load-use interlock when needed (the Table 7-13 `2/1` case), and `SWC1` uses one. `D_b` includes these interlocks only when applicable; cache service remains outside these instruction latencies. `U_b` holds **UNKNOWN** costs and path terms; it is not zero. `trips_b(n)` is the symbolic count in the inventory and varies across conditional blocks.

Unknown terms retained explicitly:

```text
U_b = lrintf call/return latency
    + memset latency
    + LWC1/LW/SWC1 cache-service and miss stalls beyond the documented instruction latency
    + sync_out/cache-writeback latency
    + TICK clock reads, stage-hook/instrumentation latency
    + any data-dependent FPU early-completion or branch-path adjustment
    + any CPU/RDRAM, DMA or queue interaction (UNKNOWN; no per-effect measurement assigned)
```

The symbolic sum is the complete model statement. It is not numerically closed because the call, memory, path, and measurement terms are not available. No emulator result is substituted for them.

## Analytic FPU-latency sum (one stated scenario)

For a full-context, normal nontrivial `t64_expf` path, sum the manual execution latency and documented dependent-result interlock for each counted FPU operation visible in the captured assembly. This is an **ANALYTIC operation-latency sum for one scenario**, not a full instruction schedule, a lower or upper bound on stage time, or a claim that every sample row took this path. It omits integer issue and instruction interleaving; any overlap or structural stall outside the explicit serial dependencies is not resolved here:

| Per active row, per head | ANALYTIC PClocks | Derivation |
|---|---:|---|
| Convert dot and score scale | 26 | `CVT.S.W (5+1) + 3×MUL.S (5+1) + 2×C.cond.S (1)` |
| `score - max` exponential | 104 | `10×MUL.S (5+1) + 7×ADD.S (3+1) + 2×SUB.S (3+1) + CVT.S.W (5+1) + 2×C.cond.S (1)`; excludes `lrintf` body |
| Running sum | 4 | Dependent `ADD.S (3+1)` |
| Normalize and update maximum | 37 | `DIV.S (29+1) + MUL.S (5+1) + C.cond.S (1)` |
| Quantization divide before `lrintf` | 31 | `DIV.S (29+1) + dependent-result interlock (1)`; excludes `lrintf` body |
| Per active row subtotal | **202** | Sum above |
| Per head scale `maxw/32767` and compare | 31 | `DIV.S (29+1) + C.cond.S (1)` |

The multiplier/divider/add/sub cycles include their instruction's execution latency and the dependent-result interlock, not integer issue cycles. No `lrintf`, `memset`, cache, callback, or stage-hook cost is included. If an exponential takes the documented short/exception path, this subtotal changes; the exact inputs were not available to establish that count.

At the **ANALYTIC full-context ceiling** `n=128`, five groups × two layers × two passes give 20 attention calls per output token; 8 heads give 160 head calls and `20×8×128=20,480` active rows. The conditional subtotal is therefore:

```text
C_FP,scenario = 20,480 × 202 + 160 × 31
              = 4,141,920 cycles
              = 4,141,920 / 93,750,000 s
              = 44.18048 ms ANALYTIC
```

Dividing this scenario sum by the **MEASURED-PHYS 82.043 ms** stage anchor gives a numeric ratio of **53.85%**. That ratio does **not** show that the FPU accounts for 53.85% of the observed time: the subtotal is not a cycle-accurate schedule and does not resolve issue/operation overlap or pipeline stalls. The arithmetic difference (**ANALYTIC 37.86252 ms**) is not an attributed residual or saved-time estimate. It bundles all excluded integer/load/store issue, `lrintf`, `memset`, cache, `sync_out`, instrumentation and other unknown effects, plus differences between the scenario and actual active position/FP branches. Since the active position for token 3 and the exact FP inputs are unavailable, the actual `n`-specific stage fraction remains **UNKNOWN**. The subtotal is for workload characterization only and is not a tuning target.

## What would close the gap

- Bind the exact token-3 state position and per-head `n` to the fv3_r1 run artifact; preserve the stage's input arrays or a digest-verified, privacy-cleared derived trace. This determines the dynamic row count and exp clamp/branch paths.
- Obtain instruction-accurate timing for the linked `lrintf` implementation and `memset` call path, including caller/callee FPU interlocks; the CPU manual's instruction table does not give library routine cost.
- Measure the isolated CPU-side cost of the `sync_out` cache action and the `S_ASOFT` instrumentation with matched inputs. Keep such a probe separate from the current physical anchor.
- Measure cache hit/miss and CPU/RDRAM contention for the actual addresses/working set. The capture reports stage wall time but does not apportion those effects.
- If a queue or DMA interaction is suspected, capture the relevant completion/queue state across the `asoft` boundary. No such cost is inferred here from adjacent `akey` or `aval` stage times.
- Re-run a future frozen prediction on a held-out physical case and report raw timing plus uncertainty. This note performs no new console run.
