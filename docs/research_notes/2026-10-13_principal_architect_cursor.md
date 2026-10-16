# Principal architect cursor (live; overwrite in place; history in ULTRA_DECISION_LEDGER.md)

Decision notes: `2026-10-13_principal_architecture_assessment_and_long_queue_v1.md`, `2026-10-14_principal_architecture_thinking_v2.md`, `2026-10-15_redteam_synthesis_colibri_flash_gemma.md`, `2026-10-15_wrx80_engram_training_recommendation.md`, `2026-10-16_pre_coordinator_resume_synthesis.md`.

## Coordinator 2-Minute Review Index (Friday 04:00 Resume)
- **NEW OWNER DATA POLICY (2026-10-15):** Do not admit new code, mathematical, or non-English material to training. The former reasoning-based SLM pilot is blocked; see [English-only SFT dataset acquisition & admission audit](2026-10-15_english_only_sft_acquisition_and_training.md) and `training_material/instruct/README.md`. Four raw SFT datasets were pinned and acquired, 8,036 train/555 heldout candidates passed full independent v2 content rescan; existing long English/facts queue uses unverified older data, so coordinate its next safe admission boundary without interrupting a running checkpoint. **Only the strictly filtered, source-receipted dataset is eligible for a future private SFT pilot, pending locked-eval checks and coordinator approval.**
- **Principal review (2026-10-15 22:50, before 04:00 run):** (a) L200 0.308 vs chance 0.245 (≈+3.5 SE) is real but small; **L210b knowledge mix (0.302) did NOT beat plain web at matched 5B tokens** — knowledge_v1 is not the breakthrough; SFT + teacher corpus remain the levers. (b) **Data-policy conflict:** refined_v2 'general' contains finemath0 (207M math tokens) and the 'reasoning' family is math → under the new no-math/no-code policy, build an English-only refined_v3 (drop finemath + reasoning) before the SFT base/any new pretraining, or get an explicit owner exception for reusing L200/L210b as bases. (c) GEMINI_ENGRAM2 strict verifier = NUMERIC_MISMATCH (logit CRC fails nintendo/water) — root-cause before adopting INT4-table Engram (Decision 1).
- **Quality scorecard (adopted 2026-10-16, from published-SLM eval inbox item 7d8c566):** report four SEPARATE dimensions for every candidate, never one blended score: (1) factuality — 600-MC likelihood (chance 0.245) + free-form + 48×128 strict; calibration: Falcon-H1-Tiny-90M 37.5%, SmolLM2-135M 36.7%, IBM Granite-350M 55.5% (plain answer-text), ours L200 30.8% at ~25M/5B tokens → expect a ~35–40% ceiling for N64-sized dense cores; Engram/retrieval must carry facts beyond that; (2) instruction following — IFEval 120-prompt subset + private suite (Falcon-90M 65% strict-instruction shows tiny models can follow with good SFT); (3) response efficiency — median output tokens and early-EOS rate at **16/32/64-token budgets** (Falcon's 480-token median = 4+ min at ~2 tok/s; brevity is a first-class N64 requirement → SFT data should favour concise answers and clean EOS; track length distributions in matched SFT experiments); (4) N64 performance — measured ms/token at full 128 context, RDRAM, bit-exact parity. Prioritise the cheap 16/32/64-token heldout eval (host-only, no console) as the first gate for SFT variants.
- **Primary Briefing Document:** [`docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md`](docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md) (comprehensive synthesis of simulator recalibration, engram audit, factual evaluations, and activation fusion).
- **Core Architecture Decisions Pending Approval:**
  1. *Adopt L30 Resident Core + Uncompacted INT4 Engram v2:* Compressing the 8 tables to INT4 (35.65 MB) allows all 1,048,632 uncompacted rows to fit within the 64 MiB SummerCart64 SDRAM (48.2 MB total ROM), eliminating address wrap and avoiding destructive compaction (which collapses to a 1.79% hit rate on unseen text).
  2. *Mandate Factorized r128 Head ($W_A, W_B$, 0.55 MB):* Full tied INT4 head (2.16 MB) causes an 8.41 MiB OOM crash when paired with Engram v2. Factorized head keeps peak RDRAM at 7.23 MB (< 7.60 MB limit).
  3. *Admit Targeted SFT on WRX80:* 5B pretraining checkpoints (`L200`, `L210b`) broke out on factual likelihood (0.308 MC acc, 64% preference), but base models score 0/48 on generative QA due to formatting. Admit an SFT pilot (`L90c`) once `L120` completes.
  4. *Sol Microcode Activation Fusion:* Eliminate the FP32 RDRAM intermediate staging buffer between SwiGLU and Q24 quantization to finalize activation fusion.
- **Verification Commands to Reproduce:**
  - `python3 codesign/tools/recalibrated_simulator_v2.py` (prints multi-resource lifetime model and validation errors)
  - `python3 codesign/tools/rdram_floorplan_visualizer.py --config all` (renders cycle-accurate RDRAM floorplans)
  - `python3 -m unittest experiments/t64_quality/test_rdram_floorplan.py` (hardware alignment & non-overlap unit tests)
  - `python3 -m unittest experiments/t64_quality/test_sd_engram_pipeline.py` (MicroSD engram pipeline & 8 KiB RX FIFO contention simulation)
  - `python3 -m unittest experiments/t64_quality/test_sol5_activation_fusion_host_v1.py` (bit-exact activation fusion arithmetic tests)
  - `ssh wrx80 "powershell -Command \"(Get-Content T:\\z-scratch\\t64q1\\queue\\english_facts_long_20261013\\state.json | ConvertFrom-Json).jobs | Select-Object id, state, completed_utc\""` (WRX80 queue state)
- **Committed Files in `0976200` & Floorplan / MicroSD Engram Updates:**
  - MicroSD Engram Pipeline: [`codesign/tools/build_sd_engram_bank.py`](codesign/tools/build_sd_engram_bank.py), [`benchmarks/n64/sc64_sd_engram.h`](benchmarks/n64/sc64_sd_engram.h), [`benchmarks/n64/sc64_sd_engram.c`](benchmarks/n64/sc64_sd_engram.c), [`experiments/t64_quality/test_sd_engram_pipeline.py`](experiments/t64_quality/test_sd_engram_pipeline.py), [`docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md`](docs/research_notes/2026-10-16_microsd_engram_architecture_v1.md)
  - Co-Design Skill: [`.agents/skills/n64-rdram-floorplan-codesign/SKILL.md`](.agents/skills/n64-rdram-floorplan-codesign/SKILL.md)
  - Visualizer & Header: [`codesign/tools/rdram_floorplan_visualizer.py`](codesign/tools/rdram_floorplan_visualizer.py), [`codesign/include/rdram_memory_map.h`](codesign/include/rdram_memory_map.h)
  - Simulator: [`codesign/tools/recalibrated_simulator_v2.py`](codesign/tools/recalibrated_simulator_v2.py), [`docs/research_notes/2026-10-15_simulator_recalibration_telemetry_and_lifetime_v2.json`](docs/research_notes/2026-10-15_simulator_recalibration_telemetry_and_lifetime_v2.json)
  - Floorplan Guide: [`docs/research_notes/2026-10-16_rdram_memory_floorplan_and_lifecycle_v1.md`](docs/research_notes/2026-10-16_rdram_memory_floorplan_and_lifecycle_v1.md), [`docs/research_notes/2026-10-16_rdram_floorplan_and_lifecycle_v1.json`](docs/research_notes/2026-10-16_rdram_floorplan_and_lifecycle_v1.json)
  - Engram Audit: [`experiments/t64_quality/audit_engram_v2_compaction_and_collisions.py`](experiments/t64_quality/audit_engram_v2_compaction_and_collisions.py), [`docs/research_notes/2026-10-15_engram_v2_compaction_and_collision_audit_v1.json`](docs/research_notes/2026-10-15_engram_v2_compaction_and_collision_audit_v1.json)
  - Activation Tests: [`experiments/t64_quality/test_sol5_activation_fusion_host_v1.py`](experiments/t64_quality/test_sol5_activation_fusion_host_v1.py), [`experiments/t64_quality/test_rdram_floorplan.py`](experiments/t64_quality/test_rdram_floorplan.py)
  - Synthesis & Ledger: [`docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md`](docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md), [`docs/research_notes/ULTRA_DECISION_LEDGER.md`](docs/research_notes/ULTRA_DECISION_LEDGER.md)

## Current state (2026-10-16 Pre-Coordinator Resume)
- MicroSD Engram Bank & Zero-Stall Pipeline (T64-Engram-SD): Ground-truth storage tiering resolved. Non-parametric engrams reside on MicroSD (512 MB to 16 GB, 4.19M entries), not Cartridge SDRAM (fixed 64 MiB chip). Zero-wait prefetch issued at Cycle 0 hides 350 µs SDIO latency behind Layer 0-2 compute (>149 ms margin). 4 KiB clamped PI DMA bursts prevent SD RX FIFO overrun (memory_arbiter.sv 327.68 µs stall threshold). All 8/8 pipeline tests passed.
- Lead architecture: resident recurrent core L30 (d512, 10.9M INT4, 3 phys layers) + Engram v2 or full tied head. Engram v2 with factorized r128 head fits comfortably (7.23 MB RDRAM, 433.4 ms/token physical). Full tied head cannot be co-resident with Engram v2 or streamed FFN (exceeds 8 MiB limit).
- RDRAM capacity maximizer frontiers solved: maximum context length is 1024 tokens (816 KB KV, +1.81 MB headroom in Config B); maximum dense FFN dimension is 2048 dims for resident core (6.62 MB peak, 1.41 tok/s); maximum streaming FFN slab is 4096 dims with phased reuse (6.78 MB peak). Production C memory map header with `_Static_assert` emitted to `codesign/include/rdram_memory_map.h`.
- Best measured N64: trained L30 end-to-end, bit-exact, 439.815 ms/token (2.274 tok/s) at full128 context (SOL5 promoted exact GEMV,120.662 body/121.866 head MMAC/s,6,498,368 B RDRAM high-water). PWD=5 streaming FFN achieves 96.9%–99.7% overlap (adds 56–238 ms compute, HWM 7,597,480 B at 7.60 MiB constraint). PI transfer planning rate 14.76 MB/s.
- Simulator recalibrated (Lane C): multi-resource RDRAM buffer lifetime model achieves -0.009% error on L30, +1.51% on Engram v2, and -9.14% on Streamed FFN against physical fixtures (`codesign/tools/recalibrated_simulator_v2.py`).
- Engram v2 audit (Lane M): 1,062-row active table compaction (~79 KB) collapses from 100% prompt hit rate to 1.79% on unseen FineWeb, degenerating into training memorization; INT4 table quantization compresses 8 tables to 35.65 MB, allowing the entire 1,048,632 uncompacted rows to fit within 64 MiB SDRAM (48.2 MB ROM, 18.0 MiB headroom). Zero joint 4-head collisions across 100K validation tokens.
- Factual quality (Lane M): 5B token training breaks through 0.26–0.29 chance baseline! L200 achieves 0.3083 MC acc (p<0.001); L210b achieves 0.3017 overall with History breakout to 0.380 (+0.13 over chance) and Science to 0.340. 48x128 pretrain base generations remain 0/48 strict correct (syntax fluent, needs SFT).
- Activation fusion (Lane H/X Bridge): 100% verified on host (SwiGLU direct bits, reciprocal norm division, Q24 quantizer; 536.9M reciprocal pairs passed).
- Queue status: L160, L150, L200, and L210b completed; `L120_rcsk_moe_prevtoken_early` running; E: at 25.07 GiB (healthy).

## Active owners
| Area | Owner | Status |
|---|---|---|
| GPU queue (WRX80) | scheduled task "Tensor64 English Long CUDA Queue" | L160, L150, L200, L210b SUCCEEDED; L120 running; state `T:\z-scratch\t64q1\queue\english_facts_long_20261013\state.json` |
| SOL5 | Sol | DONE afdf022; default439.815 ms/token,120.662 body/121.866 head; integer fusion638.807, strict full128/wide/precision gates pass; ready for coordinator integration |
| Autonomous Lane C & M synthesis | Gemini | DONE (briefing note `docs/research_notes/2026-10-16_pre_coordinator_resume_synthesis.md`, ledger updated, simulator & engram audits complete) |
| Physical console | Sol / Gemini | idle / AUX rebooted 2026-10-16T16:30:47Z; final SOL5 capture accepted, lock free, no staged ROM |
| Teacher corpus / GLM review | owner hold | do not restart without owner direction |

## Open TODOs for Friday 04:00 Coordinator Resume
- Architecture selection: adopt L30 core + uncompacted INT4 Engram v2 (48.2 MB ROM) with factorized r128 head.
- Queue admission: admit targeted SFT on L200/L210b to unlock the verified 0.308 factual likelihood into formatted QA generation.
- Complete activation fusion on RSP microcode (remove FP32 RDRAM intermediate between SwiGLU and quantizer).


## 04:00 coordinator start brief
0. **First:** implement `2026-10-16_coordination_strategy_v1.md` first increment (coordinator inbox, routing table, owner check-in on priorities/teacher services/ping cadence). Review the SFT agent's work (`2026-10-15_english_only_sft_acquisition_and_training.md`) as the first inbox item. (written 2026-10-15 22:35 local)
1. **WRX80 unreachable from Mac via SSH (root cause 2026-10-16: macOS Local Network privacy blocks non-root LAN connects from the agent's app; ARP and WRX80 are fine; root `sudo -n ssh` works; owner GUI fix: Privacy & Security > Local Network). WRX80 itself is up (sshd running, GPU busy on L120). Use Desktop Commander device WRX80 (id 42de1787-a0f4-47ad-abc7-ac9f4c7bc7f1) until fixed; likely switch/NIC 'Ethernet 3' or Mac neighbor-cache issue post-panic.** First: check host/network; then queue `--status` (expected L200 done/running → L210b). If stalled, run `--tick` manually and read the blocker. Do not restart services blindly.
2. GEMINI_ENGRAM2 reviewed (see ledger): speed OK (Engram +8.1 ms/token) but strict verifier NUMERIC_MISMATCH (logit CRC fails on 2/5 prompts) — dispatch Gemini/Sonnet to root-cause before building on it; SOL5_DONE: full128 exact default439.815 ms/token; >=120 body/head, wide gate and optional one-fence integer fusion638.807 strictly accepted. Integrate scoped results from the SOL5 report; retain synthetic streamed/no-head limits.
3. Review other agents' new Tensor64 work since 14:00 (instruction-SFT sources/compile c7f0a0e/5ff9d6c, IFEval notes 0c6fcd9/a4d4286, SC64 unified lock + crash auto-reboot a14a619, microSD Engram bank pipeline fbd3f18/2a65fa0): check for overlap with L90b/SFT v5 plans and the console protocol.
4. When L200 (and later L210b) finish: read 48×128 generations first, then the per-1B factual-likelihood curve; decide SFT base (L200 vs L210b) and queue SFT; then N64 port with Engram.
5. Open: Qwen 125B characterization stopped before the needle test (raw: /tmp/qb, T:\z-scratch\qwen125b_cpu_bench_20261014); resume or close out its PENDING playbook row. Re-create hourly auto-continue only if budget allows.

## State

- GLM_EVAL_PROGRESS 2026-10-16T22:07:30Z 9f1bef0 — owner lets Mac Flash continue; global restart hold blocks new managed Mac loads; live stream fleetw8:p2B, estimated1.11texttok/s/25,758tokens (native rate pending); WRX80 Flash T3 live, no completed score; SSH disconnect survival unresolved before reboot.

- GLM_EVAL_PROGRESS 2026-10-16T21:31:57Z 2298881 — Flash native parity/phase/seed qualified; UTF8fixed first-pass resumedMoshiw8:p26;230GBtotal/190GBexpertbudget and15.06GiBhotGPUtier; Eread-only,full32K+4Kreserves; T1–T5scorespending.

- GLM_EVAL_PROGRESS 2026-10-16T21:12:12Z ac8c02d — native Colibri selected by owner; both E models available read-only; WRX80 original/candidate qualification live Moshiw8:p1Y, GPU pause until2026-10-17T20:40:49Z; Qwenrestart onlyownerasks; T1–T5scorespending.

- GEMINI_ENGRAM3_DONE 2026-10-16T17:38:00Z 328e88c — physical N64 hardware 100% bit-exact across all 5 prompts (160/160 tokens); root-caused NUMERIC_MISMATCH to stale expected fixture division vs reciprocal multiplication; host regression test added and passing; ROM candidate build_v3 built (c396abe)

- SOL5_DONE 2026-10-16T16:30:47Z afdf02259cca07b8a1037ab36bc22f8d6abbaf9e — default439.814810 ms/token,120.661903 body/121.865833 head MMAC/s; durable library promoted with native byte parity and wide4096 gate. Final optional RSP activation fusion638.806562 ms/token,121.082495 body/121.769100 head,6,897,040 B; integer BFP24 staging, one fence, down GEMV consumes codes directly. All7 required captures strictly reverified,43 focused tests and six library groups pass; console idle/AUX rebooted, lock free. Streaming evidence reused; no SOL5 GPU/queue changes. See SOL5 completion audit.

- SOL5_PROGRESS 2026-10-16T16:13:07Z — inline-wait GEMV physically accepted at 439.814810 ms/token, 120.661903 body / 121.865833 head MMAC/s; matching 4096-column wide gate passes. Durable library promoted with native text/data byte parity and six host groups. One-fence integer BFP24 SwiGLU/quant candidate native/host accepted, physical capture active. Reuse streaming evidence. No SOL5_DONE yet; see SOL5 Current cursor.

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
- GLM_EVAL_PROGRESS 2026-10-16T16:43:12Z 96acfbc — eval report/explicit131K+32Kthinking+4Kfinal staged; T1expanded62497tokens at pinned9cccb784;C11.4GB/T17.6GB insufficient forGGUFs;Qwenstoprestoreauthorized butnotstopped;trainingpreserved.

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
- "Stale atomic queue state" / `state.json.new` left behind: a leaked handle on `state.json` (2026-10-16: Desktop Commander `read_file` in node PID 25348). Find it with `T:\z-scratch\tools\sysinternals\handle64.exe -nobanner english_facts_long_20261013`, close only that handle (`-c <h> -p <pid> -y`), and move `.new` over `state.json` after diffing. Never read queue files with DC `read_file`; use PowerShell `[IO.File]::ReadAllText`.
- Console hung: reset needed only if the ROM ignores AUX reboot.
