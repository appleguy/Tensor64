# A2 CDB3-MoE P3p at fast PI: frozen event-SIM held-out prediction (v1)

t64-codesign, 2026-10-22 14:40 PDT, committed before any console session of ROMs f5f65346 (P3p ctrl v2) or accaf187 (P3p
fast v3). `freeze.py` = C router model (661d99d9) x PI-fast v2 rate (frozen 5d450d4b, ratio 0.76406), event sim exported
read-only at agent/codesign-eventsim d3eaa629. Output `heldout_a2_pifast_v1_prediction.json` (sha in SHA256SUMS).

| case | ctrl SIM | fast SIM (band) | fast - ctrl SIM (band) |
|---|---|---|---|
| p5_sd8_hold_steady | 956.39 | 911.13 [902.2, 920.8] | -45.26 [-54.2, -35.7] |
| p5_steady | 936.15 | 895.10 [886.1, 904.5] | -41.05 [-50.0, -31.8] |

Pre-data reading (SIM, `diag_split.py`): without the router the A2 base is 855.5 at fast PI (CPU 376.7 + RSP 472.4 serial,
PI busy 713.0 no longer binding; CDB3 dense 836.2). The deferred router adds +55.6 at fast PI vs ~0 at ctrl PI because no PI
fence waits remain to hide its 400 chunks; they run forced at token end and gate the next token's first expert load.
HYPOTHESIS to test next if the console agrees: put the router chunks in the CPU's RSP waits (471 ms/token), not PI fence waits.
Scoring: `codesign/tools/score_paired_batch_v1.py --kind pifast` (forecast[case][ctrl|fast].wall_ms_per_token).
