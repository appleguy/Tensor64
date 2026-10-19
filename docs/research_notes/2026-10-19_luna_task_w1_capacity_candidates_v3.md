# Luna task v3: W1 capacity screen v2.1 (MoE cost fix, Engram-on-SD, combined families) (2026-10-19 16:50 PDT)

Delegate task (Codex gpt-6-luna xhigh) from the T64 Co-design Lead (`t64-codesign`). Receipt to me is authorized: finish by writing
the zd result file this tab was given (no herdr message, no selector). Timebox ~40 min. Read first: `codesign/tools/capacity_candidates_v1.py`,
its tests, `docs/research_notes/2026-10-19_capacity_candidates_pareto_v1.md` (your predecessor's v2 output, e1c174b), and
`docs/research_notes/2026-10-17_sd_measured_v1.md` sections 3-4. Rules from `2026-10-19_luna_task_w1_capacity_candidates_v1.md` still
apply (evidence labels MEASURED-PHYS / SIM / ANALYTIC on every number with a source path; no console; commit to main with tests).

## Outputs (do NOT overwrite v1 outputs)
- Code: edit `codesign/tools/capacity_candidates_v1.py` in place (keep v1 behavior reachable only where noted), tests in
  `codesign/tools/test_capacity_candidates_v1.py`.
- Results: NEW dir `codesign/results/capacity-candidates-v2/` (predictions.json, candidates.json, candidate_rows.md). The existing
  `capacity-candidates-v1/` and `e2e-stage-primitives-sol5-v1/` must stay byte-identical (check sha256 before/after; `run()` currently
  rewrites the calibration files and the v1 report: add `--report PATH` and only write calibration files when absent or identical).
- Report: NEW `docs/research_notes/2026-10-19_capacity_candidates_pareto_v2.md`.

## Fixes (review findings by the Co-design Lead on e1c174b)
1. MoE expert compute is charged at pure RSP MAC rate (`expert_macs / (rate*1000)`). The measured streamed-FFN fixture
   (`stream-fit.json`) shows a 3*512*f bank costs ~2.18x pure MAC once quant/epilogue/act stages and CPU row/element work are counted
   (case 1: 56.75 ms added vs 26.06 ms pure MAC). Charge each expert FFN call with the same fitted stream model `_stream_cost` uses:
   stage coefficients x counts(ef, n_calls, d) + `cpu_row_element_overhead_ms_per_weight_param` x params, plus
   `resident_slowdown_ms_per_byte` x expert PI bytes; n_calls = layers x total_loops x top_k. Generalize `_stream_counts` to take d
   (currently hardcodes D0). For INT2/INT8 experts scale only the gemv portion by 120.7/rate (as stream does). Label
   "SIM-EXTRAP; fitted to three MEASURED-PHYS streamed banks". Report v1 vs v2.1 ms for every MoE row on the old frontier.
2. MoE RDRAM for prefetched routes: with `prev_token`, `early_layer` or `token_id_hash` and experts held across loops, the next token's
   experts are fetched while the current token's are in use -> expert RDRAM = 2 x layers x top_k x expert bytes (v1 counted 1x).
   `at_layer`/`current` stays 1x (no prefetch; PI serialized as now). Refetch rows keep 2 x one expert.
3. Per-loop LoRA and per-layer-embedding projection are also pure-MAC; do not refit, but label them "LOWER BOUND (pure MAC)" in the
   report and table.
4. `_stream_cost` fitted `per_transfer_setup_ms_fit` is negative (-0.146 ms); clamp it at 0 for prediction and say so in the report.

## New candidate families (all INT4 unless noted; keep the old families)
A. **Engram on SD (owner ask: use the 512 MB SD).** Engram tables with rows x m, m in {1.5, 3, 6, 9, 12, 14}, stored on the SD card
   (INT4 bytes = sum(rows) x heads x d_head x bytes_per_param("INT4"); 1x = 35.65 MB; check 14x <= 512 MB). Per-token cost: the
   physical unbatched random-read measurement for H = len(orders) x heads = 8 lookups: +6.53 ms/token uncontended, +7.58 ms/token
   in the contended profile (`2026-10-17_sd_measured_v1.md` lines 96 and 112; MEASURED-PHYS); use 7.58 as the point value and serialize
   it on the token path, plus the existing Engram E2E compute (8.07 ms; v1 already adds it). Drop the 528 B SDRAM Engram PI bytes for
   SD rows. Flag "UNMEASURED: SD random reads concurrent with PI streaming from SDRAM" whenever a row also streams from SDRAM. SC64
   SDRAM payload drops by the table bytes (that freed space is what families B-D use). Also add the clustered-layout scenario
   (+0.98 ms/token at H=8, measured) as a separate ANALYTIC row labeled needs-trainer-work "locality-preserving Engram hashing".
   Trainer support: rows is a T64CSConfig `engram_v2` field -> trainer-ready; runtime needs the SD Engram path.
B. **Max resident width with the tied head.** R0 core + Engram 1.5x (SDRAM) and + Engram 6x (SD), shared_ffn_hidden in
   {1152, 1216, 1280, 1344, 1408, 1536}; report the largest RDRAM-feasible (<= 7,597,480 B) width for each.
C. **MoE on top of Engram.** Engram 1x (SDRAM) or Engram 6x (SD); MoE num_experts {4, 8, 16, 32, 64}, expert_ffn_hidden {512, 1024},
   top_k 1, route sources prev_token and at_layer, experts held, shared_ffn_hidden {512, 1024}. SC64 and RDRAM checks with fix 2.
D. **Streamed / ping-pong cores on Engram-SD.** core_resident False, n_groups 2, loops_per_group [2,2] and [3,3] (and [4,4]),
   FFN 1024 and 1536, Engram 6x on SD; plus streamed per_pass FFN banks f in {512, 1024} on Engram 6x SD (needs-trainer-work flag).
E. Verify trainer expressibility for A-D: instantiate `T64CSConfig` (experiments/t64_quality/t64cs_hybrid.py) at tiny size on CPU
   with engram_v2 + use_moe/prev_token, and with engram_v2 + core_resident False/n_groups 2, run one forward pass, and record
   pass/fail per family in the report (do not train).

## Report v2 contents
1. One-paragraph change log vs v1 (fixes 1-4) and the MoE v1-vs-v2.1 delta table.
2. **INT4-only** Pareto (unique params vs ms/token) at 667 and 1000 ms: exclude INT2, INT8, INT4_ROW_SCALE and every
   ANALYTIC-FROZEN-PREDICTION kernel row from this table (list them in a separate "pending ROM 1a" table).
3. Named rows: R0, R0_engram_1p5x (= L255 recipe), L257 as trained (R1_ffn2048), R2_loops6 (= L258), and the best feasible row of each
   family A-D at <= 667 ms and at <= 1000 ms, each with ms [80%], RDRAM B, SC64 payload B, SD B, PI B/token, binding resource,
   unique and active params, trainer-ready yes/no, evidence labels.
4. A placement table: for the best A+C and A+D rows, what lives in RDRAM / SC64 SDRAM / SD and the bytes of each.

## Finish
Run the tests (`python3 -m pytest codesign/tools/test_capacity_candidates_v1.py -q`), commit on main (scripts/check_upstream_main_only.sh
first; pull --rebase if origin moved; never touch other agents' dirty files), then write the zd result.json with the commit, the
report path, and a <=1200-char summary that names the best INT4 row per family at 667 ms and 1000 ms.

## Addendum 16:45 PDT (Co-design Lead): SD reads serialize with PI DMA (MEASURED-PHYS)
`2026-10-17_sd_measured_v1.md` section 3 (lines 17-24, 62-76): a 512 B SD read issued during a 64 KiB PI DMA from cartridge SDRAM does not
overlap it (DMA alone 4,467 us; sequential = concurrent = 5,290 us). So in family A, charge each SD lookup ~0.82 ms of PI-bus time
in addition to token-path time: for rows that also stream from SDRAM, add 8 x 0.82 ms to the PI-bus occupancy (it competes with the
stream, not just with compute) and replace the "UNMEASURED" flag with this measured serialization (label MEASURED-PHYS, source above).
