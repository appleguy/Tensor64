# b-7bk.8.20: Tick idle-gap attribution (token 127, KV255 only apples-to-apples)

Tables: idle_by_window.csv (all 4 KV, both profiles, per window), events_run2-t/3-t.csv (independent traced runs, waits 270.52 / 270.43 ms, head 43.5, post 96.87: stable). Script: attribute_idle.py.

Identity at KV255 lower: model idle 316.94 = cadence 817.32 - model CPU busy 500.4. Trace-side: plain-ROM 810.565 - (trace wall 875.25 - waits 270.5 - bookkeeping 62.645 = 542.1 CPU busy) = 268.4 idle (~270.5 waits).
Gap 316.94 - 270.5 = 46.4 ms = 41.7 ms **CPU busy in the trace that the model does not price** + 6.8 ms model overrun (817.32 vs 810.565). Upper: 39.3 + 13.0.
Unpriced 41.7 ms by window (trace wall - waits - model busy; lower): head 35.6, post 53.0 (88.6 vs 62.645 bookkeeping => 26.0 left), L0 15.9, L4/L6/L8 +4.9/+7.8/+7.5 (20-cmd layers), other layers -0.8..-2.6 (layers sum +25.5), tail_cmds -9.7 (model prices 9.98 busy where trace has 0.28 non-wait CPU).
Candidate-cause verdicts: wait-vs-idle accounting = 41.7 of the 46.4 (model CPU busy short; waits themselves match); head/post CPU-RSP overlap = the 26.0 head/post remainder and the tail -9.7 (rank-head/argmax bracket placed in tail in model, in post in trace); SD/PI start overlap: not separable, no stamped interval on the SD/PI start in this trace.
Not a mechanism: the head/post 62.645 ms bookkeeping split is unknown (only the sum is measured), the per-layer +4.9..+7.8 on even layers has no stamped cause, and the trace exists only at KV255, so any correction would be a fit. No replay change; upper misses at KV191.5/247.5 stay (-2.160% / -2.122%).
KV dependence: model CPU busy is 421.2/458.3/495.4/500.4 ms (lower) at KV135.5/191.5/247.5/255 vs fixed trace non-wait 542.1; 'unpriced' therefore shrinks with KV, so the ~1 ms upper misses are the KV-scaled CPU price (p75 group), not idle accounting.

Held-out: no other token or ROM trace with CPU stamps exists under results/ (only token 127, runs r2/r3 of one ROM). Nothing to hold out since no rule was added.
Console-probe request: stamp-ROM trace (same b-nt89/b-7bk8181 stamps) at a lower-KV token (e.g. token ~40, KV~135) plus stamps splitting head/post bookkeeping (CRC/status/guard/heap) from compute and an SD-start/PI-start stamp; then per-window unpriced CPU can be tested against KV.
