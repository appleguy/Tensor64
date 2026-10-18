# Grade: GLM Flash (WRX80) final P1 on bca62a9 (with L246/L247 rows) - 2026-10-18

Useful; supersedes the old-P1 answer. All four criteria pass; arithmetic checked (L247-L246 -0.0686, L241-L220 -0.0104,
L246-L240 +0.0195, L242-L240 +0.0029).
- Noise SE 0.004-0.006 (HYPOTHESIS; old answer said ~0.010) -> to be measured by wave25 seed replicates (L252/L253).
- Findings it calls real: rows help (1.5x -0.0245), INT4 costs ~0.014 vs INT8 at matched rows but 1.5x INT4 more than repays it,
  tokens dominate (2.8x tokens -0.069), knowledge mix costs general NLL (+0.0195 at 1B). Head geometry is a dead knob.
- Recommendation adopted as the next confirmatory arm: **L254 = L247 (2.8B, knowledge mix) with L241's 1.5x INT4 rows**
  (spec `queue_long_v2_append_wave26_l254.json`); switch to 1.5x if val NLL <= 3.151 and free-form >= .625.
- Rule of thumb (HYPOTHESIS): ~+50% rows per 2-3x tokens. Do not use MC600/IFps (n=120) to decide.
Order: wave25 1B seeds first (noise), then L254 (~4.3 h) on the first free 4090 lane.
