# Principal architect cursor (live; overwrite in place)

Decision note: `2026-10-13_principal_architecture_assessment_and_long_queue_v1.md`.

## State (2026-10-13)
- WRX80 long queue LIVE (commits c4a9339/884091e/55c4a63; L10 started ~22:30 local 2026-10-13, 131072 tok/step = 64x accum8 x256, smoke ~162k tok/s; full queue ~13-15 h; params L10 24.65M, L20 20.98M, L30 10.89M, L35 14.43M INT3, L40 45.11M, L50 24.65M, L60 20.98M INT3; INT3 has no export path yet): runner `experiments/t64_quality/queue_english_facts_long_wrx80_v2.py`, state `T:\z-scratch\t64q1\queue\english_facts_long_20261013\state.json`, scheduled task "Tensor64 English Long CUDA Queue". Jobs L10 g11, L20 g3, L30 resident_core, L35 resident_core_big (INT3), L40 unique12, L50 g11_noloop, L60 g3_int3; 1.0B tokens each, locked 48×128 eval after each; runs `T:\z-scratch\t64q1\runs\longq_*_20261013`.
- Wave 2 appended (b5448a0): L70 g3_head128, L80 resident_core_head128, L90 SFT placeholder (blocked_pending_principal: set base after evals). head_rank option + export_tile_bits_v1 (INT3 export parity ok, but nibble-aligned = no byte saving; dense 3-bit pack + RSP unpack needed for INT3 to pay off).
- Tokenizer study done: keep frozen 8K; factorized head is the lever (decision note).
- PWD=5 physical run DONE (owner-approved): strict-verified 14.76 MB/s = planning rate.
- 2026-10-14 post-reset: L10/L20/L30 done, L35 running; priority.json set (L80→L110→L100→L120→L140→L130→…). Eval extraction + MoE prev_token_early finishing in flight. Resident-block ROM (8f99aeff) RUN on hardware: bit-exact, CPU scale epilogue = bottleneck (thinking_v2); SOL3 handoff given to owner.
- In flight 2026-10-14: Engram v2 (L110), prefetchable MoE (L120/L130), depth sweep + random-depth (L140). Next: RCSK `streamed_ffn_layers` option; teacher-distilled simple-English data arm (Mac Qwen).
- Owner directives: planning PI 14.76 MB/s (PWD=5, strict-verified); standing permission for physical N64 runs; hot KV 128; aggressive quantization over shrinking; English-only, no code/persona.
- SOL_DONE 2026-10-14T05:36:57Z — integrated into decision note 2026-10-14
- SOL2_DONE 2026-10-14T06:26:15Z 3e8c15ddbbb3edbdbc3223c8ff07196eff55e5fc

- 2026-10-14 ~19:00Z post Mac kernel panic (Mac up since ~16:27Z): owner said DO NOT restart the GLM/z-voice review or the teacher pilot automatically; teacher corpus (f2512f3) waits for owner direction. SOL/Luna GLM audit: z-agent docs/research/MAC_GLM_JOB_HEALTH_AND_TEACHER_SLOT_2026-10-14.md (uncommitted). WRX80 unaffected: L80, L110 (Engram), L90b SFT done; L100 running. In flight: L80-vs-L110 Engram extraction; likelihood factual eval finish.

- 2026-10-14 12:35 local: queue stalled 12:12–12:33 — orphan `python -i` (PID 30116, parent gone, from a rate-limited worker) held worker.lock; killed, queue resumed. If ticks return Last Result 2 with GPU idle, check for stray python holding T:\z-scratch\t64q1\queue\english_facts_long_20261013\worker.lock. E: floor now 20 GiB (owner, 7bcbc55); T: 46 GB free after Mac archive.
- L100 (resident core, 8 loops, head r128): val NLL 3.486/3.151 vs L80 (4 loops) 3.518/3.184 → only −0.03 for 2× compute.

- Factual likelihood eval (c5f175d): all 7 models 0.26–0.29 MC vs chance 0.245 (SE≈0.018) → no factual knowledge yet; Engram NLL gain ≠ facts; SFT hurt free-form. Decision: L200_lead_5b (L150 config, 5B tokens, factual eval every ~1B) queued after L160→L150 (5c6278b). Teacher core-knowledge corpus still awaits owner go-ahead post-panic.

- 2026-10-14: Sonnet worker took the RSP **scale-epilogue** half of Sol sub-goal 3 (note → 2026-10-14_rsp_scale_epilogue_physical_v1.md). RSP attention remains for Sol/Gemini if dispatched — do not duplicate.

- 2026-10-14 ~21:30Z: owner reset N64; CORRECTION: the FPE crash captured in sol3_resident_rsp_v2_20261014/run4_postreset_capture is from **Gemini's engram_microbench ROM** (gp/META rom_build_id t64rom1:engram01; engram_reference.c:188 engram_dequantize_row fp16→fp32 scale mul.s, likely denormal/invalid scale → Unimplemented Op); Gemini's upload had replaced the staged Sol3 ROM, so Sol3 never ran. e2e worker is running Sol3 build4 unchanged. Sol out of usage; e2e-decoder Sonnet worker owns the fix + physical rerun, then the first end-to-end trained-L30 decoder on N64 (note → 2026-10-14_e2e_decoder_L30_v1.md). Gemini owns Engram on-device (owner confirmed).
- GEMINI_ENGRAM_DONE 2026-10-14T21:43:28Z a12d70a

- **MILESTONE 2026-10-14 21:5xZ:** trained L30 runs end-to-end on N64, bit-exact, 1.83 tok/s, 6.36 MB RDRAM (thinking_v2). e2e ROM honors AUX reboot. Gemini Engram on-device merged (a12d70a; hash/fetch timings are EMULATOR, SD 793 µs physical); Gemini next integrates Engram into e2e decoder — coordinate SC64 use.
- SOL4_DONE 2026-10-14T23:40:41Z a985ca1084f970ac741bbfe09764a2e5a10fc044 451.68 ms/token
- SOL3_DONE 2026-10-14T23:43:46Z 1a7526b53a3923a17b7c0180ac42d664b198daf9

- 2026-10-15 00:2xZ: SOL3_DONE + SOL4_DONE integrated (kernel lib: 547.7→451.7 ms/token, 2.21 tok/s, bit-exact; GEMV still ~97 MMAC/s). knowledge_v1 built (simplewiki 57M + facts 138M tokens; 4cc commits); **L210b_lead_5b_knowledge** queued after L200 (mix 0.70/0.08/0.06/0.16). TODO before queue end: add a runner `--skip` sidecar and skip stale `L210_lead_5b_knowledge` (+evals) — superseded by L210b. SOL5 + Gemini Engram-integration handoffs given to owner.

- 2026-10-15 ~01:45Z: queue stalled after L150 training — CPU-only Qwen llama-server counted as "competing GPU process". Fixed (1c07268): llama processes block only if GPU memory ≥1 GiB. Queue resumed with L150 eval. If ticks return 2 with GPU idle: run `--tick` manually to read the blocker.

## On resume
0e. If a `SOL4_DONE` line exists: read `2026-10-14_kernel_library_and_optimization_v1.md` summary; update ms/token + per-stage table in thinking_v2; feed new kernel telemetry to the simulator recalibration.
0d. If a `GEMINI_ENGRAM_DONE` line exists: read `2026-10-14_engram_on_device_v1.md` summary (on-device Engram fetch µs/token, SD tier, exporter parity); integrate into thinking_v2 + latency model.
0c. If a `SOL3_DONE` line exists: read `2026-10-14_sol_rsp_epilogue_attention_v1.md` summary; if a ROM is ready, run it physically (owner granted standing console permission) via a Sonnet worker with the HIL skill; integrate.
0b. [SOL2 integrated 2026-10-14 into thinking_v2] If a `SOL2_DONE` line exists: read `2026-10-14_sol_resident_block_rom_and_int3_pack_v1.md` summary, integrate, mark integrated; resident-block ROM run done 2026-10-14.
0. If `docs/research_notes/2026-10-13_sol_red_team_and_compute_model_v1.md` exists (or a `SOL_DONE` line is in this file), read its summary section, fold verified points into the decision note, then mark it "integrated" here.
1. `ssh WRX80`: check GPU utilization + long-queue state. If the queue is not running/registered, finish the runner (see note) — never duplicate GPU jobs.
2. For finished L-jobs: read real 48×128 generations first, then metrics; verify checkpoint SHA; update the frontier table in the decision note.
3. If the queue would drain within ~6 h, append the next ranked jobs (SFT v5 on best base, factorized head, INT3/mixed QAT, MoE at matched active bytes).
4. Commit notes and code on main after `./scripts/check_upstream_main_only.sh`, staging only own files.
