# G3 replay gap (b-7bk.8.14)

Reference 777.092 ms/token = 128-token timed mean, steady cadence, KV 128..255 (mean 191.5), 3x3 ring.
Replay (single token, cold start, `token_triage --expanded --overlap --conservative`): 824.143 ms (+47.05).

## Per-unit replay timeline (single token)
PI 708.26 ms busy, one contiguous run from t=0 (pi_weight x20); RSP 395.09 (rsp_scaled_i4_group 353.22, attention chunks 41.78);
CPU 304.57 (softmax 148.80, activation_quant 62.06, norm_quant 48.20); SP DMA 57.92. PI idle only after t=708.26: 115.88 ms tail (last group's RSP 63.7 + CPU ~50 not hidden).
Replay is PI-bound plus an exposed tail. Gap classes:

| class | effect | evidence |
|---|---|---|
| cold-start single token vs steady cadence | -20.0 ms (824.14 -> 803.20, `analyze_ring_prefetch`) | capture shows PI load active at token entry (TICK_BOUND_SCOPE.md ring mismatch) |
| softmax priced at n=256 smooth worst (43,595 ticks/head) vs the run's mean | -2.4 ms cadence (803.20 -> 800.82); CPU service -16 ms but mostly off the PI critical path | in-situ lever8 capture: 38,937 ticks/head mean (0.8306 ms x 20480 calls), kv mean 191.5 |
| remaining | +23.7 ms (+3.05%) | not closed |

## Applied
`price_graph(softmax_kv_positions=n)`: in-situ physical mean level x measured affine kv shape (`softmax_weight_calibration.json: in_situ`, provenance PHYSICAL in-situ, software bracket). `analyze_ring_prefetch --softmax-kv n`.

## Result (cross-token cadence, prefetch FIFO)
kv=191.5: 800.817 ms vs 777.092 (+3.05%, outside +-2%). Held-out slope: kv 135.5 -> 795.25, 247.5 -> 806.38 (+11.1 ms) vs physical A windows 0-15 776.72 -> 112-127 801.64 (+24.9 ms); model under-predicts kv slope by ~14 ms, i.e. other kv-dependent classes (value reduce, attention DMA/RSP padding) are not scaled. Not within +-2%; not claimed.

## Next
Remaining 47 ms/token PI idle in the prefetch run is dependency stalls behind RSP/CPU in the compute chain; needs an overlap probe (CPU softmax concurrent with RSP K/V command) under sc64_session, not run (console unavailable to this pass). 80.64 ms long tail: not the gap (priced-only replay already overshoots).
