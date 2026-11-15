# Tick r10: token-127 console CPU-op stamp pricing

Host-only replay. Signed residual is **physical elapsed minus modeled elapsed** (negative means modeled overrun). Targets are plain-ROM total_ticks, not the 874.4 ms traced stamp span. The lower/upper profiles use the existing p25/p75 measured CPU group prices, not fitted residuals.

| KV positions | Physical ms | Lower model | Lower residual | Lower % | Upper model | Upper residual | Upper % | Modeled CPU idle lower / upper |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 135.5 | 776.700 | 780.667 | -3.967 | -0.511% | 782.755 | -6.055 | -0.780% | 359.485 / 359.157 |
| 191.5 | 777.100 | 791.801 | -14.701 | -1.892% | 793.889 | -16.789 | -2.160% | 333.506 / 333.178 |
| 247.5 | 801.600 | 812.347 | -10.747 | -1.341% | 818.614 | -17.014 | -2.122% | 316.938 / 320.789 |
| 255 | 810.565 | 817.320 | -6.755 | -0.833% | 823.587 | -13.022 | -1.607% | 316.938 / 320.789 |

**Incomplete** at the conservative ±2% condition across both existing profiles: all four lower-profile points pass; upper misses KV191.5 by 1.247 ms beyond its 15.542 ms tolerance, and KV247.5 by 0.982 ms beyond its 16.032 ms tolerance. Measured **explicit syncpoint/tile-counter waits** total 270.5 ms, versus modeled total CPU-idle gaps 316.9–359.5 ms. They are related but not identical metrics: the replayed idle includes unscheduled resource gaps in addition to explicit waits. Do not fit the difference.

Measured console evidence: plain-ROM elapsed 776.7 / 777.1 / 801.6 / 810.565 ms. The traced stamp span contains roughly 62.645 ms of CRC/status/guard/heap bookkeeping outside total_ticks, excluded from pricing. The trace's 40.907 ms rank-head bracket contains RSP work and a nested 20.517 ms argmax loop, so the argmax is priced once, and the separately derived CPU-only rank-head remainder is 5.965 ms. Likewise, the 6.077 ms Engram bracket includes RSP/CPU activity already priced: CPU-only remainder 2.964 ms after subtracting 3.113 ms. These remainders are measured from interval unions in independent traced ROM runs 2 and 3, reproduced by derive_op_overlap.py. The 6.40 ms Tick sampler service remains untouched.

Model invocation: replay_phases(False, kv, poll_mode="both", observed_pi_busy_ms=715.77, group_profile="lower" or "upper", cpu_events=True, cpu_op_stamps=True). Head/post stamps are opt-in, and analytic head_post=True may not be combined with them; no per-KV adjustment is present. Candidate explanation for remaining mismatches: SD/PI start overlap, CPU/RSP command overlap at the head and post, and explicit-wait versus total-idle accounting need finer aligned trace intervals. Without that source evidence, do not add a correction.

Replay: PYTHONPATH=. /Volumes/NVM/AI_Agent_Runtime/venvs/t64-tick-cpsat/bin/python3 codesign/tick_e2e/b7bk818/r10_cpu_op_eval.py 255 (and 135.5, 191.5, 247.5).
