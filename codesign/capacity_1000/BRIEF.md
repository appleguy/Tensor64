# Brief: wider core/experts within 1000 ms/token (for Web Extra High architecture design)

Ask: choose a geometry for the next G2-B successor maximizing quality at <=1000 ms/token (Tick upper), given hardware limits below. We priced geometry, not quality: judge which of the candidates (RESULT.md) buys the most accuracy per byte.

Shipped: 126.8M (active 38.3M), d512, ffn 704 shared / 640 expert, 10 experts top-1, rank-128 head, INT4, ctx256, 778.2 ms; Engram 805M on SD.

Findings:
1. Binding constraint is RDRAM fit of the core (shipped strict headroom 16016 B), then PI bytes (~80–88% of cadence), RSP compute not binding.
2. Time headroom is largely unusable by widening the core; it is usable by experts (SC64 SDRAM, ~66.7 MB now, 8–16 experts fit at narrower width) and, under the stretch RDRAM tier, a ~+15% wider core.
3. Max active params +9% strict / +18% stretch; max total ~135–137M.

Sweep table: RESULT.md (strict and stretch Pareto, 24 and 34 rows). Recommended: balanced_margin_75ms, max_active, max_capacity per tier.

Questions to settle: (a) is stretch RDRAM tier acceptable; (b) embed on SD acceptable (latency); (c) more narrow experts vs wider shared FFN for quality; (d) head rank 128 vs 192/256; (e) Engram lookups/rows.

Unknowns: ±4% Tick error on extrapolated rows (REPLAY_GAP.md: kv slope under-predicted ~14 ms); no quality model; SD latency not priced; sim-unvalidated until a console probe.
