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

## Console follow-up: pos 40 and pos 127 traces with head/post/SD/PI stamps (b-7bk.8.20, f3650b2f build)
Raw: /Volumes/NVM/Tensor64-Private/results/b-7bk820-tick-probe (abba order p,pos40,pos127,p; all 128 tokens exact). Tables: events_pos40.csv, events_pos127_new.csv, pos*_ops.csv, pos_window_compare.csv (compare_positions.py). Replay (attribute_idle.py) NOT rerun at pos 40: the Tick replay only models the PI-fast timed regime, and pos 40 is prefill (slow PI, no logits); comparison is trace-side. pos 40 = KV~168 (KV = pos+128), not 135.
ABBA total_ticks (128 tokens): p 4724.50M / 4724.54M; pos40 +0.42%; pos127 +0.51%; traced token itself +0.10% (pos127).
Head at pos127 (43.0 ms unpriced): PI fast set 33.5 + SD token start 7.26 + input decode 0.35 + ~1.9 other; pos40 head 9.7 = SD start 7.4 + decode 0.36. So the head excess over a prefill token is the PI-fast timing switch (33.5 ms), not CPU compute.
Post/bookkeeping at pos127 (62.6 ms outside elapsed): logits CRC 49.58, status 12.95, guard 0.015, heap/aux 0.08; PI fast clear 2.31 in-token. pos40 (no logits): status 12.16, guard 0.016, heap 0.074.
Fixed ops identical at both tokens (KV-independent): router 16.88/16.89, engram 6.10/6.07, SD start 7.26/7.39, status update 12.95/12.16.
Per window unpriced CPU, pos127 minus pos40 (KV +87): odd layers L1/L3/L5/L7 +1.8/+2.3/+2.1/+2.4, L9 +7.0, tail_cmds +0.2 (command wall +14.4, waits +14.4); even layers -47..-57 and L0 -33.5 because pos 40 runs with slow PI (PI regime, not CPU). Waits and command windows differ by <0.4 ms per layer.
Mechanism backed at both tokens: the fixed-cost ops above (router, engram, SD start, status update) and an odd-layer unpriced CPU of ~29-31 ms/layer that grows ~0.026 ms per KV; even-layer unpriced differs by PI regime so no KV slope can be taken from pos40. Tick replay untouched (t64-tick-idle owns it).

## Pass 2: held-out stamp-ROM trace at pos190 (b-7bk.8.20)
Raw: /Volumes/NVM/Tensor64-Private/results/b-7bk820-tick-probe/p2 (abba p,c,c,p; build b-t820/c = --g3-rsp-group-trace --g3-rsp-trace-token 190; plain 128/128 exact in both p runs). Tables: events_pos190.csv, pos190_ops.csv, calibration key cpu_ops_pos190_b7bk820.
ABBA total_ticks (128 tokens): p 4724.62M/4724.66M, c 4744.40M/4744.45M = +0.42% (<1%). Traced token (idx 63 = pos190): 787.99 ms vs plain 783.89 ms (+0.52%).
Regime: PI fast (even-layer windows 70-72 ms like pos127's 68, not pos40's 125). The 33.5 ms PI fast set is a one-time switch at pos127 (idx0): at pos190 head_pi_fast_set 0.011 ms, post clear 0.011 ms (pos127 2.31). Head 9.7 ms = SD start 7.38 + decode 0.35 (no unpriced excess).
Fixed ops again identical: router 16.99, engram 6.08, SD start 7.38, status 13.42 (outside elapsed), CRC 49.61, guard 0.016, heap 0.080.
Per-window unpriced CPU pos190 vs pos127 (KV+63): L1/L3/L5/L7 35.0/35.4/35.3/35.3 vs 30.9.. (+4.1..4.5), L2 36.3 vs 32.2, L9 34.4 vs 30.3 (+4.0); L0 56.1 vs 52.1 (+4.0): ~+0.065 ms per KV per layer window (uniform across odd and even), tail_cmds 0.23.
Held-out replay: lower/upper at KV318 give modeled 859.07/865.34 ms vs plain idx63 783.89 ms = -9.6%/-10.4% (residual -75.2/-81.5 ms). Modeled idle 316.94/320.79 is identical to KV255: the replay saturates at KV255 and does not extend to KV318, so this is a replay-range failure, not a CPU-term failure. The traced-token busy time is flat-to-rising with KV (+4 ms/window over +63) while the physical plain token (783.9) is below pos127's 810.2 (idx0 includes the 33.5 ms one-time PI switch). No refit, no replay edit.
Note: the replay KV axis labels (135.5/191.5/247.5 = 16-token bin means centred idx 7.5/63.5/119.5 +128; 255 = idx0) put idx63 (pos190) at KV191.5 on that axis, where the existing replay residual is -1.89%/-2.16% (r10_residuals.md); the lead's KV~318 label is pos+128 on a different axis. Both reported.

## Pass 3: correct the position axis before scoring (no refit)

The previous KV318 residual is invalid. The sustained guest records
`index = pos - 127`; the input at zero-based runtime position `pos`
attends over `pos + 1` keys. The capture's terminal reports 128 output
rows, a 128-token prompt and a final KV count of 255. The physical
range is **128..255**, and **pos190 = decode index 63 = KV191**.
Neither “pos+128” nor the bin center 191.5 is the exact row's KV count.
Runtime pos127 is decode index 0 / KV128 (first PI-fast switch); decode
index 127 is runtime pos254 / KV255. They are not interchangeable.

`replay_aligned_pair.py` binds the retained plain/trace/trace/plain
result and input receipts. Both ROM identities are paired, all share
the real-data bank/model/oracle pins and all four 128-row ID/CRC tapes
agree. The position-190 plain target is **783.887851 ms**; the two
trace arms average **787.988427 ms** (+0.523%). Holding existing r10
prices and the PI-overlap assumption fixed, exact KV191 gives:

| Existing profile | Replay ms | Physical minus modeled | Relative |
|---|---:|---:|---:|
| lower | 791.701931 | −7.814080 ms | −0.997% |
| upper | 793.789184 | −9.901333 ms | −1.263% |

Both pass ±2% against this one exact row. The prior upper-profile
**bin-mean** misses still stand; a single aligned point is not a
whole-token certification or a reason to fit the CPU-idle difference.
The physical in-situ affine replay now rejects counts outside
128..255 and labels scaled costs as derived, not as direct measurements.
Remaining evidence: separate CPU work from wait using aligned brackets
at the failing upper-profile bins in the same PI regime. No new
physical work was performed for this analysis.

Replay from the Tensor64 checkout:
`python -m codesign.tick_e2e.b7bk820.replay_aligned_pair /Volumes/NVM/Tensor64-Private/results/b-7bk820-tick-probe/p2`.
Source hashes and numerical values are in `aligned_pair_receipt.json`.

## Pass 4: all 127 steady positions of the retained plain ROM (no refit)

The full exact-axis replay finished successfully. For each position, the
target is the mean of the two **plain-ROM** repeats at the same runtime KV
count. The two trace-ROM repeats bind the IDs/CRCs and the stamped row;
we do not score trace-ROM elapsed as the plain target. Startup index 0
(the first PI-fast switch) is excluded.

| Existing profile | Plain mean | Replay mean | Pooled residual | Worst single residual | Outside ±2% |
|---|---:|---:|---:|---:|---:|
| lower | 787.261 ms | 793.363 ms | −0.775% | −1.088% (idx82 / KV210) | 0/127 |
| upper | 787.261 ms | 796.529 ms | −1.177% | −1.635% (idx127 / KV255) | 0/127 |

The historical bin-mean misses do not reproduce in this exact-axis p2
screen. This removes them as a reason to add or tune a CPU cost against
this capture, not as a reason to discard the older separate comparison.
Keep both r10 profiles unchanged. The next predictive gate is independent
ROM/end-to-end evidence at matched KV and PI regime; the only jointly
stamped steady index here (63/KV191) is not a per-window attribution at the
other 126 positions, a held-out ROM, or a Falcon timing measurement.

Replay: `python -m codesign.tick_e2e.b7bk820.screen_aligned_steady /Volumes/NVM/Tensor64-Private/results/b-7bk820-tick-probe/p2`.
See `aligned_steady_receipt.json` for source hashes and aggregate results.
