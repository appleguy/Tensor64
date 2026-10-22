# x5v6 trace mechanism tools (A2 P3 diagnosis, 2026-10-22)
Inputs: x5v6 ROM trace CSVs (`<capture>/trace/<case>.csv`, MEASURED-PHYS) and ELFs. Outputs are ANALYTIC aggregations.
- `pi_gaps.py CSV...`: PI busy/idle per token and the largest ISSUE(k+1)-COMPLETE(k) gaps (PI-bound => wall = busy + gaps).
- `fence_stage_diff.py A.csv B.csv`: per-token stage totals, fence time, ISR, RSP wait; B-A.
- `quant_by_pass.py A.csv B.csv`: quant-stage delta per layer-pass (static layout effects show in every pass).
- `pass_lag.py A.csv B.csv`: per-pass timeline of token 2, B lag vs A (where the compute front falls behind).
- `gap_window.py CSV K`: CPU activity inside the PI idle gap before load K.
- `loop_alias.py ELF FUNC [CALLEE]`: loops of FUNC that call CALLEE and share its I-cache lines (VR4300 16 KiB direct-mapped).
Finding: P3 (97d22ca) +6.03 ms/token vs P1G = t64_quantize_act loop aliasing lrintf after main.o grew (see frozen_prediction_v2.json).
