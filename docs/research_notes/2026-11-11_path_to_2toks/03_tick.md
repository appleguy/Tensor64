# Phase 3 — Tick sensitivity prices

Every latency below is **MODELED, priced-only**, not a physical measurement, bound or quality result. The extension uses the existing expanded event DAG and replay engine; no shared module or calibration was changed. The current trained ROM remains the authority.

## Reproduce

Run from `/Volumes/NVM/AI_Coding_Projects/Tensor64`:

```sh
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m unittest codesign.tick_e2e.test_analyze_path_2toks -v
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_path_2toks --scenario-file docs/research_notes/2026-11-11_path_to_2toks/milestone_scenarios.json --output docs/research_notes/2026-11-11_path_to_2toks/tick_scenarios.json
```

Use `--scenario NAME` repeatedly for a narrow rerun, `--list` to enumerate scenarios, or `--scenario-file PATH` for explicit encoded transfer sizes. The JSON contains scenario inputs, PI bytes/requests, cache use, resource loads, interval utilization, source hashes, operation-level unpriced counts and graph omissions.

## What is modeled

- The source graph retains two visits to each of ten layers, prior-token routing, resident head/router/Engram projection, three ring slots, 256 hot-KV tokens, and the opt-in cross-token FIFO prefetch schedule. It does not invent another prefetch speedup on top of that baseline.
- PI pricing is `ceil(57.967 + 2.407765 * bytes)` CP0 ticks. The five-cycle sensitivity multiplies only the data slope by `5/6`; it leaves setup unchanged. Physical gateware feasibility and guard correctness remain separate prerequisites.
- Every tensor tile retains its two scale bytes per 512 weights. Q3/Q2 alter code bits only; norms and metadata are retained. Lossless factors alter encoded traffic but retain all logical decoded RSP work and SP-DMA bytes. No compression ratio is claimed attainable merely because it was simulated.
- Cached data are stable shared-weight prefixes. Routed-expert hits are never assumed. Cache bytes are deducted once in the encoded representation, and the model rejects capacity beyond the existing free space plus scratch cut and explicitly modeled ring savings. An encoded ring must actually be implemented before those savings exist.
- Variable-size encoded traces reserve the largest shared prefix plus largest expert suffix in every ring slot; maxima may come from different layers. The decoder reserve must cover additional resident code, tables, output staging and scratch, not just an allocation named scratch.
- The optional 435-tick group price is supported by two distinct standalone probes after upward rounding: `g3_paired_pi_irq_calibration.json` has stream slope 434.228346 ticks/group with interrupt-chained G3-sized PI transfers; `rsp_pi_paired_group_calibration.json` has stream slope 434.244271 with CPU-polled 64 KiB transfers and interrupts disabled. The IRQ probe includes Count halt-poll/IRQ observation but excludes command DMA; the CPU-polled probe must not be described as IRQ evidence. Neither is an exclusive in-situ service calibration. Replacing the legacy 608-tick body price is **not an additional implementation speedup**: the physical runtime already uses paired code.
- Extra decode ticks are added to each streamed-layer RSP group, including each repeated visit; resident head/Engram groups receive no compression discount or decode penalty. These decode prices are explicit, unvalidated sensitivity inputs awaiting a kernel probe.
- Shape A changes traffic to the existing shared448/expert384 proposal but retains the old decoded compute. It is a traffic-only sensitivity, not a compiled architecture or a capacity/quality claim.

## Baseline and scope

There are 66,219 priced and 25,618 unpriced events per token. Unpriced service is explicitly diagnostic-zero; RDRAM contention, runtime input/SD handoff, tokenizer/UI work and several CPU/RSP/SP-DMA classes remain incomplete. `tick_scenarios.json` lists them all. Source/calibration changes detected during this sweep: 0.

The PI-zero counterfactual retains the graph and every other priced service. It answers what this incomplete graph costs if logical chain PI service vanishes; it does not identify the real console floor. Resource loads overlap and must not be added as wall time. The head is already resident: shrinking vocabulary/head gets no per-token PI credit in this graph.

## Canonical sensitivity sweep

All byte counts are modeled transferred chain bytes per token. The cache column is actual encoded data retained after alignment, not its requested upper budget.

| Scenario | Cadence ms | PI service ms | Chain bytes | Cached bytes |
|---|---:|---:|---:|---:|
| `baseline` | 774.089 | 708.197 | 13,786,880 | 0 |
| `pi_zero` | 456.608 | 0.000 | 13,786,880 | 0 |
| `setup_zero` | 774.064 | 708.172 | 13,786,880 | 0 |
| `fast_pi` | 656.060 | 590.168 | 13,786,880 | 0 |
| `resident_19600` | 773.103 | 707.211 | 13,767,680 | 19,200 |
| `paired_body` | 759.267 | 708.197 | 13,786,880 | 0 |
| `cpu_half` | 767.970 | 708.197 | 13,786,880 | 0 |
| `sp_dma_zero` | 773.059 | 708.197 | 13,786,880 | 0 |
| `q3_expert` | 710.971 | 645.079 | 12,558,080 | 0 |
| `q3_ffn` | 641.541 | 575.649 | 11,206,400 | 0 |
| `q3_all` | 599.462 | 533.570 | 10,387,200 | 0 |
| `q2_all` | 483.449 | 358.944 | 6,987,520 | 0 |
| `fast_q3_all` | 510.538 | 444.646 | 10,387,200 | 0 |
| `fast_q2_all` | 471.485 | 299.124 | 6,987,520 | 0 |
| `shape_a_traffic` | 570.533 | 504.641 | 9,824,000 | 0 |
| `fast_shape_a_traffic` | 495.768 | 420.538 | 9,824,000 | 0 |
| `fast_paired` | 641.238 | 590.168 | 13,786,880 | 0 |
| `fast_q3_paired` | 495.716 | 444.646 | 10,387,200 | 0 |
| `bytes_0p95` | 738.683 | 672.792 | 13,097,600 | 0 |
| `bytes_0p9` | 703.278 | 637.386 | 12,408,320 | 0 |
| `bytes_0p875` | 685.567 | 619.676 | 12,063,520 | 0 |
| `bytes_0p8` | 632.459 | 566.568 | 11,029,600 | 0 |
| `bytes_0p75` | 597.046 | 531.154 | 10,340,160 | 0 |
| `bytes_2of3` | 538.037 | 472.145 | 9,191,360 | 0 |
| `bytes_0p5` | 482.482 | 354.111 | 6,893,440 | 0 |
| `fast_bytes_0p8` | 538.036 | 472.144 | 11,029,600 | 0 |
| `fast_bytes_0p75` | 508.524 | 442.633 | 10,340,160 | 0 |
| `fast_bytes_2of3` | 490.352 | 393.458 | 9,191,360 | 0 |
| `fast_bytes_0p5` | 470.679 | 295.097 | 6,893,440 | 0 |
| `fast_bytes_2of3_cache16384` | 490.215 | 392.774 | 9,175,360 | 16,000 |
| `fast_bytes_2of3_cache524288` | 485.864 | 371.022 | 8,667,200 | 524,160 |
| `fast_bytes_2of3_cache1048576` | 481.377 | 348.585 | 8,143,040 | 1,048,320 |
| `fast_bytes_2of3_cache524288_early` | 490.352 | 371.016 | 8,667,072 | 524,288 |
| `fast_q3_paired_decode32` | 498.283 | 444.646 | 10,387,200 | 0 |
| `fast_bytes_2of3_cache524288_decode32` | 502.587 | 371.022 | 8,667,200 | 524,160 |
| `fast_q3_paired_decode64` | 500.850 | 444.646 | 10,387,200 | 0 |
| `fast_bytes_2of3_cache524288_decode64` | 519.310 | 371.022 | 8,667,200 | 524,160 |
| `fast_q3_paired_decode128` | 505.984 | 444.646 | 10,387,200 | 0 |
| `fast_bytes_2of3_cache524288_decode128` | 552.755 | 371.022 | 8,667,200 | 524,160 |
| `zlib_stock_cache_decode64` | 650.353 | 579.328 | 11,278,016 | 524,160 |

## Interpretation of the canonical sweep

The five-cycle PI path provides the large capacity-preserving hardware improvement, conditional on a guarded design that closes timing and passes console exactness. Setup amortization and the existing tiny free RDRAM budget are much smaller. The graph becomes compute/dependency limited as PI bytes fall; timing gains therefore do not remain proportional to the byte reduction.

The lossless two-thirds traffic cells are hypotheses, not a measured compressor result. The later targeted section uses the actual host compression screen instead. Q2, Shape A and Q3 require independent quality evidence. A sub-target nominal cell with only a few milliseconds of margin is especially unconvincing while unknown services and contention remain.

`fast_bytes_2of3_cache524288_early` and its distributed counterpart use nearly the same cache capacity but have different cadence. Capacity alone is insufficient: the saved transfers must fall on the controlling schedule. This is why the first implementation should preserve per-load bytes and queue timing, rather than subtracting aggregate milliseconds from the console wall.

## Tests

All 14 final focused tests passed in 47.782 seconds of host test runtime. They check the existing baseline and PI-zero anchors, byte/metadata conservation, fixed decoded work, setup handling, variable encoded trace maxima, cache capacity, absence of assumed expert hits, retained unknown work, resource utilization bounds, and decode-frontier bracketing/rejection of sampled nonmonotonicity. They do not claim physical validation.

## Architectures not assigned an invented latency

Exact self-speculation/MTP needs a graph for causal batched verification, expert-set union traffic, draft generation, rejection/rollback, extra KV/live activation storage and accepted-token distribution. This extension has no such graph. No `current_ms / tokens_per_block` result is reported. Weight tying/depth/width changes likewise require a source-backed compiler and revised kernels before a full architecture number is defensible. Quality experiments and their smallest implementation prerequisites are in the quality and plan phases.

## Targeted actual-encoding and mixed-Q3 cases

Inputs are `lossless_tick_input.json` and `measured_encoding_scenarios.json`. Only encoded byte sizes are host measured. All end-to-end times, decoder budgets, cache placements and utilization below remain **MODELED**. The worst encoded routed expert is selected separately for each layer; these are not a measured runtime route trace.

The distributed 524,160-byte cache assigns 52,416 bytes per shared prefix. This lies inside the first layer Q compressed matrix (106,304 encoded bytes), so a 64-byte-aligned cut is not proof of an independently decodable tile boundary. A real implementation needs legal tile/matrix ranges, revised pointers and potentially extra DMA, gather or reassembly work, all currently unpriced. The cache cells are conditional scheduling sensitivities, not physically certified layouts.

| Scenario | Cadence ms | PI ms | Actual cached bytes | Ring bytes freed |
|---|---:|---:|---:|---:|
| `zlib_stock` | 672.143 | 606.251 | 0 | 0 |
| `zlib_fast` | 571.105 | 505.214 | 0 | 0 |
| `zlib_fast_cache` | 548.669 | 482.777 | 524,160 | 555,456 |
| `zlib_fast_cache_decode32` | 551.236 | 482.777 | 524,160 | 555,456 |
| `zlib_fast_cache_decode64` | 553.803 | 482.777 | 524,160 | 555,456 |
| `zlib_fast_cache_decode128` | 574.687 | 482.777 | 524,160 | 555,456 |
| `escape3_fast_cache_decode32` | 551.740 | 483.281 | 524,160 | 565,824 |
| `escape3_fast_cache_decode64` | 554.307 | 483.281 | 524,160 | 565,824 |
| `escape3_fast_cache_decode128` | 574.843 | 483.281 | 524,160 | 565,824 |
| `mixed_q3_fast` | 545.604 | 479.712 | 0 | 0 |
| `mixed_q3_cache524288` | 523.167 | 457.275 | 524,160 | 774,144 |
| `mixed_q3_cache760000` | 513.086 | 447.194 | 759,680 | 774,144 |
| `mixed_q3_cache760000_decode32` | 518.262 | 447.194 | 759,680 | 774,144 |
| `mixed_q3_cache760000_decode64` | 534.544 | 447.194 | 759,680 | 774,144 |
| `mixed_q3_cache760000_decode128` | 567.989 | 447.194 | 759,680 | 774,144 |
| `mixed_q3_cache760000_paired_decode64` | 503.398 | 447.194 | 759,680 | 774,144 |

Reproduce the complete targeted list with the JSON name list, without launching training or console work:

```sh
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_path_2toks --scenario-file docs/research_notes/2026-11-11_path_to_2toks/measured_encoding_scenarios.json --scenario zlib_stock --scenario zlib_fast --scenario zlib_fast_cache --scenario zlib_fast_cache_decode32 --scenario zlib_fast_cache_decode64 --scenario zlib_fast_cache_decode128 --scenario escape3_fast_cache_decode32 --scenario escape3_fast_cache_decode64 --scenario escape3_fast_cache_decode128 --scenario mixed_q3_fast --scenario mixed_q3_cache524288 --scenario mixed_q3_cache760000 --scenario mixed_q3_cache760000_decode32 --scenario mixed_q3_cache760000_decode64 --scenario mixed_q3_cache760000_decode128 --scenario mixed_q3_cache760000_paired_decode64 --output docs/research_notes/2026-11-11_path_to_2toks/tick_measured_encoding.json
```

## Q3 residency, repeated token intervals, and decode budget

All-streamed-matrix Q3 leaves norms/scales unchanged, frees 1,019,904 ring bytes and retains 999,680 encoded shared bytes after the declared 8,192-byte decoder reserve. Quality, decoder implementation and legal prefix layout remain unvalidated. Three-token replay gives the following two successive intervals; their equality is a finite ring-rotation check, not an asymptotic proof or complete physical model.

| Scenario | First interval ms | Second interval ms |
|---|---:|---:|
| `baseline` | 774.088896 | 774.088896 |
| `zlib_fast_cache_decode64` | 553.802581 | 553.802581 |
| `q3_ring_cache_decode0` | 492.031083 | 492.031083 |
| `q3_ring_cache_decode32` | 508.753685 | 508.753685 |
| `q3_ring_cache_decode64` | 525.476288 | 525.476288 |
| `q3_ring_cache_decode128` | 558.921493 | 558.921493 |
| `q3_ring_cache_paired_decode64` | 458.058859 | 458.058859 |

```sh
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_path_2toks --tokens 3 --scenario-file docs/research_notes/2026-11-11_path_to_2toks/measured_encoding_scenarios.json --scenario-file docs/research_notes/2026-11-11_path_to_2toks/q3_residency_scenarios.json --scenario baseline --scenario zlib_fast_cache_decode64 --scenario q3_ring_cache_decode0 --scenario q3_ring_cache_decode32 --scenario q3_ring_cache_decode64 --scenario q3_ring_cache_decode128 --scenario q3_ring_cache_paired_decode64 --output docs/research_notes/2026-11-11_path_to_2toks/tick_three_token.json
```

The integer decode search permits at most **15 additional CP0 ticks per streamed group** under the nominal legacy-body model. That is 20 RSP clock periods, before unpriced work or runtime contention. The adjacent failing integer is 16. This is an implementation budget conditional on sampled monotonicity; it is not a measured decoder capability.

| Frontier sample | Cadence ms |
|---|---:|
| `q3_limit_0` | 492.031083 |
| `q3_limit_256` | 625.811904 |
| `q3_limit_128` | 558.921493 |
| `q3_limit_64` | 525.476288 |
| `q3_limit_32` | 508.753685 |
| `q3_limit_16` | 500.392384 |
| `q3_limit_8` | 496.211733 |
| `q3_limit_12` | 498.302059 |
| `q3_limit_14` | 499.347221 |
| `q3_limit_15` | 499.869803 |
| `q3_pi_stress_decode0` | 494.995307 |
| `q3_pi_stress_decode15` | 502.834027 |
| `q3_pi_stress_decode32` | 511.717909 |
| `unavailable_four_cycle_zlib_cache_decode64` | 522.015723 |

The PI sensitivity multiplies the data slope by the physically observed synthetic stress/idle ratio 163667/157845, or +3.688429%; request setup stays fixed. This is not a production RDRAM-contention bound. It is enough to invalidate the nominal 15-tick decoder budget at the target. The hypothetical four-cycle cell has no demonstrated timing-closed hardware or stable read aperture and is a frontier, not a proposed next flash.

```sh
PYTHONDONTWRITEBYTECODE=1 /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_path_2toks_frontier --output docs/research_notes/2026-11-11_path_to_2toks/tick_decode_frontier.json
```

**Decision implication:** the tested lossless byte ratios do not establish 500 ms at equal quality. Q3 plus residency crosses only with a nearly empty decoder/error budget in the legacy service model; substituting the paired-body calibration changes the result substantially. The most informative hardware work is to settle that service-scope mismatch and measure an actual compressed decoder under the real PI/SP schedule. Training cannot resolve this hardware uncertainty.

## No-flash intermediate milestone

The actual zlib byte-record layout, stock PI data slope, 524,160-byte stable cache and an assumed 64 extra CP0 ticks per streamed group give **650.353045 ms/token** in the same priced-only model. This is a software-only candidate for the 750 ms intermediate target, conditional on a real exact decoder achieving that cost, a legal cache ABI and complete memory accounting. It is not a measured N64 zlib decoder and does not establish the same cost for another codec. The final canonical rerun includes this scenario and pins the final helper source.

## Complete-matrix residency follow-up

The generic distributed-cache cells can split encoded tiles. A separate source-grounded witness instead pins each layer's **entire first Q matrix**: Q3 codes plus unchanged scales are **99,328 B/layer**, so ten matrices use **993,280 B**. Every retained extent ends on the original matrix boundary; no compressed-tile gather is credited. It fits the modeled **1,031,312 B** available after packed-ring savings and the explicitly reserved **8,192 B** decoder budget. This fixes the prefix-boundary problem, not the need for a real packed-memory ABI, layout relocation, code/scratch budgeting and lifetime verification.

Inputs are `whole_q_cache_scenarios.json`, output `whole_q_cache_results.json`. All cases use five-cycle PI, all streamed codes in Q3, the existing 608-tick reference group and unchanged decoded SP traffic. The remaining PI chain is **9,393,920 B/token**.

| Additional decode CP0 ticks per streamed group | MODELED ms/token |
|---:|---:|
| 0 | 492.085867 |
| 15 | 499.924587 |
| 32 | 508.808469 |
| 64 | 525.531072 |

At 15 ticks the modeled margin is only **0.075413 ms/token**. Fifteen CP0 periods equal **20 RSP clock periods** under the nominal clocks; this is a stringent *incremental* kernel budget, not a measured decoder implementation. A group here is the runtime 32-output by 64-input compute unit, distinct from the 8-output scale block used in byte accounting. Any additional unknown critical work can overturn the nominal crossing. Q3 quality is unproven, and the favorable standalone 435-tick alternative cannot be treated as a free physical speedup.

```sh
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_path_2toks --scenario-file docs/research_notes/2026-11-11_path_to_2toks/whole_q_cache_scenarios.json --scenario fast_q3_whole_q_decode0 --scenario fast_q3_whole_q_decode15 --scenario fast_q3_whole_q_decode32 --scenario fast_q3_whole_q_decode64
```

The five report files contain **81 replay cases including repeated confirmations**, not 81 independent or unique physical experiments. All recorded source fingerprints matched final files when checked by the root reviewer. Fourteen focused tests passed in **47.782 s HOST**. No training or console execution occurred.

Finally, distinguish logical resource demand from finite-window utilization: baseline PI demand is 708.197120 ms/logical token (91.487828% of cadence), while the last interval of the finite two-token replay contains only 622.799915 ms of PI spans (80.455865%). Cross-token ownership and the finite sequence boundary explain why these are different accounting questions; neither ratio is measured console utilization or a complete steady-state occupancy census.
