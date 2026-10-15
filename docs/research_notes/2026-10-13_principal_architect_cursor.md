# Principal architect cursor (live; overwrite in place; history in ULTRA_DECISION_LEDGER.md)

Decision notes: `2026-10-13_principal_architecture_assessment_and_long_queue_v1.md`, `2026-10-14_principal_architecture_thinking_v2.md`, `2026-10-15_redteam_synthesis_colibri_flash_gemma.md`, `2026-10-15_wrx80_engram_training_recommendation.md`.

## Current state (2026-10-15)
- Lead architecture: resident recurrent core L30 (d512, 10.9M INT4, 3 phys layers) + full streamed tied head; L150 = L30 + Engram v2 (-0.21 NLL, prefetchable). Streamed G3/G11 capped ~1 tok/s; INT3 costs >0.2 NLL (streamed weights only); factorized head costs +0.10.
- Best measured N64: trained L30 end-to-end, bit-exact, 451.7 ms/token (2.21 tok/s) with kernel lib; 6.36 MB RDRAM; PI 14.76 MB/s (PWD=5). Short-context caveat: ~23.7 KV positions, full context est. ~490 ms/token (HYP). Simulator held-out error +2.9%.
- Bottleneck: GEMV ~97 MMAC/s; CPU scale epilogue/attention (Sol3 RSP epilogue 195 ms/4-pass).
- Quality: fluent English after 1B tokens; SFT fluent but 0/48 factual; factual MC at chance (0.26-0.29 vs 0.245). Knowledge is the gap: L200_lead_5b, then L210b_lead_5b_knowledge (knowledge_v1 mix).
- Owner directives: English-only, no code/persona; hot KV 128; aggressive quantization over shrinking; standing permission for physical N64 runs (HIL lock + strict verifier); E: floor 20 GiB.
- Hardware boundary: SC64 SDRAM is fixed 64 MiB; deployed ROMs/Engrams must stay <=64 MiB (active rows compacted to ~79 KB) to prevent physical address wrap.

## Active owners
| Area | Owner | Status |
|---|---|---|
| GPU queue (WRX80) | scheduled task "Tensor64 English Long CUDA Queue" | order: L160 -> L150 -> L200 -> L210b (L210 skipped via skip.json); state `T:\z-scratch\t64q1\queue\english_facts_long_20261013\state.json` |
| SOL5 | Sol | handoff given; awaiting SOL5_DONE |
| Engram e2e integration | Gemini | done (L110 Engram v2 integrated into e2e_decoder_v1, 433.4 ms/token physical, 6.89 MB RDRAM) |
| Qwen 125B characterization | Sonnet worker | in progress |
| Teacher corpus / GLM review | owner hold | do not restart without owner direction |

## Open TODOs
- Confirm L210 is skipped (skip.json) so L210b runs; read generations before metrics for each finished L-job, verify SHA.
- RSP attention + scale epilogue ucode; fixed-point per-tile scale export; dense 3-bit pack for INT3 payoff.
- Re-measure at full 128-token context; feed kernel telemetry to simulator recalibration.
- Append next jobs if queue drains within ~6 h (SFT on best base, MoE at matched active bytes, refined_v3 arm).

## State

- SOL5_CHECKPOINT 2026-10-15T19:01:55Z successor to d112a96; console idle/AUX rebooted, no staged ROM. Exact scheduled GEMV: 441.771 ms/token, 119.674 body / 120.737 head MMAC/s; wide gate passes. Complete activation candidate accepted at 636.118 ms/token; standalone quantization at 574.394. CPU element preparation/reconstruction/quantization loops moved to RSP; FP32 RDRAM staging and fences remain. Inline DMA-wait GEMV build ready but unmeasured; 120 body MMAC/s target, default promotion and dataflow fusion tuning remain. No SOL5_DONE. Resume the Current cursor in `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md`.

- SOL5_PROGRESS 2026-10-15T18:35:00Z resumed f415a76: soft reciprocal, combined GEMV and vector norm physically accepted. Cached ACT GEMV passes wide/full decoder at449.070 ms/token,116.273 body/117.358 head MMAC/s; no default promotion. Q24 standalone quant native/host gates pass, hardware run active. Full activation fusion and120 target remain; no SOL5_DONE. See SOL5 Current cursor.

- SOL5_HANDOFF 2026-10-15T17:52:09Z successor-to-92382d03cf40ef19baff7ad889e1032eb18757dd console idle/AUX rebooted; matched control 469.572, split scale 466.588, scale DMA 462.091 ms/token (110.897 body MMAC/s), all original-contract bit-exact. Norm reciprocal combined 659.159 ms/token. Remaining softmax/vector-norm/combined-GEMV physical gates and full activation fusion; no SOL5_DONE. Resume Current cursor in docs/research_notes/2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md; xhigh review recommended for accumulator-carry/fusion design.

- SOL5_PROGRESS 2026-10-15T17:36:35Z b3bc0e8a87796a7c9f32de3b8d17c759f2bfdda3 combined bounded kernels accepted 740.227 ms/token; exact reciprocal norm accepted 659.159 ms/token (norm 52.265). Strided scale DMA passes wide physical CRC gate; matched decoder control active. See SOL5 report. No SOL5_DONE; full activation fusion and throughput target remain.
- SOL5_PROGRESS 2026-10-15T17:24Z b3bc0e8 — console recovered by owner Reset; norm/RoPE/SwiGLU startup canaries now exact after divider/ISA-immediate fixes. Combined full-context run5 active; timing not yet accepted. Listener now requires final DONE, never RUN. Exact norm reciprocal passes 536,887,295 host pairs and native build; physical gate pending. No SOL5_DONE.
- SOL5_CHECKPOINT 2026-10-15T13:30Z a432d37 — all new SOL5 code/progress pushed; strict streaming measurement complete. Corrected activation ROM plus two exact kernel candidates are build-ready; physical retry needs operator Reset availability, no ROM staged. SOL5 Current cursor records source/ROM SHAs, failures, host gates and next sessions; full activation fusion remains incomplete.
- SOL5_PROGRESS 2026-10-15T13:26Z f82edd9 — streamed results saved in b2a94bd; activation-prefetch exact but slower (470.918 ms/token). Combined activation canary hit SDK cache-line assertion; wrappers fixed, rebuilt, physical retry pending operator Reset availability. Exact split-scale GEMV and shared-reciprocal softmax pass host arithmetic/native builds, not yet hardware. No staged ROM; no SOL5_DONE.
- SOL5_PROGRESS 2026-10-15T13:10Z 97f61e7 — MEASURED-PHYS: streamed FFN strict pass at PWD=5, added 56.745/115.894/237.524 ms for 1.585/3.170/6.341 MB/token, overlap 99.681/98.222/96.907%, HWM 7,597,480 B; synthetic FFN/KV, head omitted. Exact GEMV promoted; fixed softmax passes but slower. SOL5 incomplete; see SOL5 Current cursor.
- GEMINI_ENGRAM2_DONE 2026-10-15T09:25:00Z 6aed37e 433.4ms/token
- SOL5_PROGRESS 2026-10-15T08:59Z b5acb92 — full128 exact control 490.144 ms/token; exact pipeline 460.673 (107.823 body MMAC/s); batching 464.075, left optional. Durable-library promotion and visible heartbeat in progress; softmax/streamed-FFN measurements pending. See SOL5 note Current cursor.
- SOL5_CHECKPOINT 2026-10-15T05:56:21Z — owner-requested budget checkpoint; see `2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md` Current cursor and linked private recovery packet. Code/build progress preserved; physical runs blocked before upload by absent AUX echo; nothing staged. SOL5 incomplete; no new ms/token or overlap result.
- 2026-10-15: PRINCIPAL PAUSED for owner usage conservation until Fri 04:00 local. Hourly auto-continue removed. Qwen 125B characterization worker stopped mid-run (resume by SendMessage to it or re-run; raw results in /tmp/qb and T:\z-scratch\qwen125b_cpu_bench_20261014; playbook row still PENDING). GPU queue continues autonomously (L200→L210b→…).
- SOL_DONE 2026-10-14T05:36:57Z — integrated into decision note 2026-10-14
- SOL2_DONE 2026-10-14T06:26:15Z 3e8c15ddbbb3edbdbc3223c8ff07196eff55e5fc
- GEMINI_ENGRAM_DONE 2026-10-14T21:43:28Z a12d70a
- SOL4_DONE 2026-10-14T23:40:41Z a985ca1084f970ac741bbfe09764a2e5a10fc044 451.68 ms/token
- SOL3_DONE 2026-10-14T23:43:46Z 1a7526b53a3923a17b7c0180ac42d664b198daf9

## On resume
1. SOL_DONE: integrated. SOL2_DONE: integrated (thinking_v2). SOL3_DONE and SOL4_DONE: integrated 2026-10-15. GEMINI_ENGRAM_DONE: merged a12d70a; integrated in latency model.
2. If a `SOL5_DONE` line exists: read its note summary, integrate into thinking_v2, mark integrated.
3. If a `GEMINI_ENGRAM2_DONE` line exists: read its note (Engram in e2e decoder), read WRX80 recommendation notes (`2026-10-15_wrx80_engram_training_recommendation.md`, `2026-10-15_engram_training_next8_v2.md`) and red-team synthesis (`2026-10-15_redteam_synthesis_colibri_flash_gemma.md`); integrate constraints (<=64 MiB SDRAM ROM, factual QA gate, sparse-LR sweep) before enqueuing next pilots; rerun physical via Sonnet worker with HIL skill.
4. `ssh WRX80`: check GPU utilization and queue state; never duplicate GPU jobs.
5. For finished L-jobs: read real 48x128 generations first, then metrics; verify checkpoint SHA; update frontier table.
6. Commit notes/code on main after `./scripts/check_upstream_main_only.sh`, staging only own files; pull --rebase first.

## Troubleshooting
- Queue tick returns 2 with GPU idle: run `--tick` manually to read the blocker.
- Orphan lock holder: look for a stray python holding `worker.lock` in the queue dir; kill it.
- Console hung: reset needed only if the ROM ignores AUX reboot.
