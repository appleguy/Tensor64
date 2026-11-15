# b-7bk.8.20 pass 2: probe terms vs replay (no replay change)
Replay (r10_residuals.md, unchanged): lower -0.51/-1.89/-1.34/-0.83%, upper -0.78/-2.16/-2.12/-1.61% at KV135.5/191.5/247.5/255. Sign: model OVERRUNS plain-ROM elapsed.
Probe term -> replay status (pos127 ms from console_probe_calibration.json cpu_ops_pos127_b7bk820):
- router 16.88 (pos40 16.89): already priced (router_next, token127 stamp 16.88); adding = double count
- SD start 7.26 (7.39): already priced (sd_token_start event, cpu_op_stamp_pricing.py)
- engram 6.10 (6.07): bracket incl. 3.11 nested RSP; replay prices CPU-exclusive 2.96 + RSP commands; adding 6.10 = +3.1 ms double count
- status 12.95 (12.16), CRC 49.58, guard, heap: outside total_ticks (post, after elapsed stop); never charged
- PI fast set 33.5 (pos40 0.002): PI-regime switch in head; replay PI occupancy is scaled to observed_pi_busy_ms=715.77 (fast regime) so it is carried by the PI term; adding as CPU = double count
Every candidate is either priced or outside elapsed; each positive addition raises modeled elapsed, so upper KV191.5/247.5 (already -1.25/-0.98 ms beyond tolerance, model too slow) can only move away. The stamps confirm the CPU-op terms; the remaining ~1 ms upper overrun is the p75 KV-scaled group price, not a missing fixed op. No mechanism without per-KV fit -> replay untouched.
Held-out pos40: not comparable (prefill, slow PI, no logits); fixed ops match the token127 prices within 0.1 ms (router, engram, SD start; status -0.8 ms outside elapsed) = the only no-refit comparison available. Odd-layer window pos127-pos40 +1.8..2.4 ms/layer over KV+87 is trace-side only.
