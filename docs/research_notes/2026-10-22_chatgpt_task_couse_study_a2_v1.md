# SDRAM + PI + CPU + RSP co-use study (SIM) and the A2 CDB3-MoE streaming ROM
class: repo-work
repo: /Volumes/NVM/AI_Coding_Projects/Tensor64
decision: Which architecture changes turn the N64's idle capacity (cart SDRAM, PI gaps, CPU and RSP time hidden under PI) into model quality inside 667-1000 ms/token, what the intrinsic tradeoffs are, and whether A2 (CDB3-MoE) runs on the console at its frozen SIM cost. t64-codesign reviews your files and commits, merges them, and reports the tradeoffs to the owner.

Owner 2026-10-21 12:1x PDT (verbatim): "I am not sure, think harder about how to meet my owner requirements (fully utilize SDRAM, PI
bus, CPU and RSP available compute). Maybe more model architecture tweaks needed to do this. Let me know if you run into intrinsic
tradeoffs. Run simulator." Owner 23:0x selector (verbatim description): "Your 12:1x PM 'think harder ... fully utilize SDRAM, PI bus,
CPU and RSP ... Run simulator' ask, as a long multi-turn simulator study with code and probe proposals. Queues behind the two above."
Standing owner rules: times come from the simulator or the console, never from LLM estimates; small RDRAM/time overshoots are
allowed if each row lists the overshoot and what would recover it; never drop a quality win (such as Engram on SD) for a small ms
overshoot.

## Inputs (repo paths; read-only in phase 1)
- S1 pick CDB3 = g5l2 (5 groups x 2 physical layers x 2 loops, d 512, 8Q/2KV, FFN 1344): 950.99 ms/token with real Engram v2
  (MEASURED-PHYS, `docs/research_notes/2026-10-21_sol11_engram_real_physical_results_v1.md`; ledger 13:3x). PI-bound: ~93.35 ms per
  1,378,688 B layer load, one DMA in flight, 3-slot RDRAM ring (`2026-10-21_x5v6_physical_results_v1.md`).
- SD: 8 x 512 B Engram reads = one 6.80-6.87 ms job that cannot overlap PI DMA. Scheduling it in the first PI gap saves 11.0-11.5
  ms/token vs the hold schedule (`2026-10-22_sol10_sd_sched_physical_results_v1.md`). The SD->SC64-BRAM lookahead slows 8 MB loads
  1.83x (`2026-10-21_cdb3_sd_bram_physical_results_v1.md`).
- MoE: expert streaming measured (`2026-10-21_moe_stream_physical_results_v1.md`). A2 = shared FFN 704 + 10 experts x 640, top-1,
  one expert per physical layer per token, route from the previous token; image ANALYTIC 63.6 MB of 64 MiB
  (`2026-10-21_cdb3_moe_sim_check_v1.md`, `2026-10-21_moe_engram_long_training_principal_notes_v1.md`).
- RDRAM: `2026-10-20_rdram_physical_answers_v1.md`, `2026-10-21_rdram_ras_physical_results_v1.md` (leave RI/RAS settings alone),
  `2026-10-21_cdb3_rdram_map_v1.md`.
- SIM tools in `codesign/tools/`: `x5v6_phase_model_v3.py` (per-token phase model; its g4 RSP-callback phase is wrong, see the SOL10
  note), `recalibrated_simulator_v2.py`, `capacity_candidates_v1.py` (`--engram-calibration v3-frozen|sol11`), `cdb3_moe_predict_v1.py`,
  `resource_codesign_sweep_v1.py`, `sim_broad_sweep_v1.py` + `docs/research_notes/2026-10-20_sim_broad_sweep_v1.md`.
- Console traces for per-engine busy time: `strict.json` (`trace.engines`) in the captures under
  `/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6*/captures/`.

## Phase 1 (now): scratch dir `/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign/chatgpt-jobc/`. No branch, worktree, ROM build or console.
1. Utilization ledger of the CDB3 token from the console traces (MEASURED-PHYS): busy ms and % per engine (PI, CPU, RSP, SD), RDRAM
   high-water vs 7,597,480 / 8,357,228 B, cart SDRAM bytes used of 64 MiB, SD bytes per token. Say where the idle capacity is.
2. SIM study, as code in the scratch dir (import the repo tools read-only): candidate changes that use that idle capacity, for
   example more or finer experts or top-2 in SDRAM, the shared/expert split, loops (weight reuse raises compute per PI byte), group
   count, attention variants, Engram heads/orders against SD bus time, lower-bit weight formats with RSP unpack (fewer PI bytes).
   One row per candidate: params total/active, SDRAM bytes, RDRAM bytes, PI/CPU/RSP/SD ms, SIM ms/token with its uncertainty, and
   the quality evidence (cite existing GPU results; otherwise mark it HYPOTHESIS). Where the SIM cannot model a change, write
   "SIM gap" and add the term.
3. Intrinsic tradeoffs: the resource pairs that cannot both be saturated, each with mechanism and measured evidence.
4. At most 3 console probes that cut the largest SIM uncertainty behind your recommended rows, each with SIM predictions in a frozen
   JSON (sha256 in SHA256SUMS).
5. A2 ROM per `docs/research_notes/2026-10-21_a2_cdb3moe_streaming_rom_spec_v1.md` (frozen SIM table there, commit 8dffd75): write
   the builder/ROM change as a patch against current origin/main (record the base sha) plus its test plan. Do not build it.
Then write the answer with STATUS: CONTINUE and the summary "phase 1 done": files, SHA256SUMS, your recommended rows and tradeoffs.

## Phase 2 (when I send it; AGENTS.md allows one agent branch at a time and the graphics job holds it now)
Apply the A2 patch in your own worktree on `agent/couse-a2`, host tests + bit-exact host oracle, build, then 3 strict sessions per
variant under `sc64_reserve` (`--who chatgpt-couse`) + sc64_session, captures under
`/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_a2moe/captures/`, results note vs the frozen 8dffd75 table; then your probes.

## Working rules
- Labels on every number: MEASURED-PHYS (with capture path) / SIM (with tool + version) / ANALYTIC / HYPOTHESIS.
- Do not poll inside a turn for more than ~10 minutes. After each milestone write the answer with STATUS: CONTINUE and stop; I send
  the next turn. A diagnosed stop is a good result.

## Never touch
The canonical checkout (read-only); git push; other branches and worktrees; other runs' captures; WRX80;
`docs/research_notes/glm_ds_prompts_20261021/` (model-comparison grading; do not open); the console in phase 1. If the console stops
responding, stop and report: the owner does physical resets.
