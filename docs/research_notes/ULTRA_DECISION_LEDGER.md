# ULTRA decision ledger (append-only; one line per decision/result)

Format: date | decision or result | ref. Cursor: `2026-10-13_principal_architect_cursor.md`. Notes: A = `2026-10-13_principal_architecture_assessment_and_long_queue_v1.md`, B = `2026-10-14_principal_architecture_thinking_v2.md`.

2026-10-13 | Foundation model English/facts/reasoning only; hot KV 128; aggressive quantization over shrinking model | A
2026-10-13 | Dominant failure is undertraining, not architecture/tokenizer; 48-step canary comparisons carry no mature-quality information | A
2026-10-13 | Tokenizer study: keep frozen 8K vocab; factorized head is the lever | A
2026-10-13 | WRX80 long queue live (L10..L60, 1.0B tokens each, locked 48x128 eval) | c4a9339/884091e/55c4a63
2026-10-13 | Wave 2 appended (L70-L90); head_rank option + INT3 tile exporter (parity ok, nibble-aligned so no byte saving) | b5448a0
2026-10-14 | Undertraining CONFIRMED for fluency: NLL 7.3->3.1 at 1B tokens, prose replaces noise; pretrain-only bases not judgeable on 48x128 | A
2026-10-14 | PWD=5 physical run: strict-verified PI 14.76 MB/s (+23.3% vs PWD=7); new planning rate | A, 2026-10-14_trained_G3_PI_PWD5_physical_v1.md
2026-10-14 | SFT (L90b) fluent but 0/48 strict factual; knowledge not stored, not format | A
2026-10-14 | INT3 QAT cost: L35 resident INT3 NLL 3.61 vs L30 INT4 3.42 (>0.2 worse despite +32% params); INT3 confined to streamed weights | A
2026-10-14 | Corpus audit: mostly clean; 'bootgroup' absent so output was hallucination; keep refined_v2, build refined_v3 arm later; Haiku audit discarded | A
2026-10-14 | Decision: teacher-distilled core-knowledge corpus + 600-item likelihood factual eval; 48x128 stays final gate | A
2026-10-14 | Engram v2 (L110): -0.21 NLL at matched active compute, ~528 B/token prefetch, ~69 MB off-RDRAM | B
2026-10-14 | Factorized head r128 costs +0.10 NLL (L80 vs L30); stream full tied head with resident core; L150 = L30+Engram | B
2026-10-14 | Depth 8 loops (L100) only -0.03 NLL vs 4 loops for 2x compute | cursor
2026-10-14 | Resident-block ROM on hardware: bit-exact; CPU FP16 scale epilogue (389.5 ms, 59%) is the bottleneck, not RSP/PI | 8f99aeff, B
2026-10-14 | PWD=5 planning rate 14.76 MB/s adopted; standing owner permission for physical N64 runs | cursor
2026-10-14 | Queue incident 1: orphan python -i held worker.lock 12:12-12:33; killed, resumed | cursor
2026-10-14 | E: read-only floor lowered to 20 GiB (owner) | 7bcbc55
2026-10-14 | Factual likelihood eval: all 7 models 0.26-0.29 MC vs chance 0.245; factual MC at chance; Engram NLL gain is not facts; L200_lead_5b queued | c5f175d, 5c6278b
2026-10-14 | Mac kernel panic: owner hold on GLM/teacher pilot; teacher corpus waits for owner direction | f2512f3
2026-10-14 | FPE crash attributed to Gemini engram_microbench ROM (fp16 scale denormal), not Sol3; Gemini owns Engram on-device | cursor
2026-10-14 | Trained L30 end-to-end on N64: bit-exact, 1.83 tok/s (547.7 ms), 6.36 MB RDRAM | 7ce89f9, B
2026-10-14 | Gemini Engram on-device merged (SD 793 us physical; hash/fetch timings emulator) | a12d70a
2026-10-14 | Sol3 RSP scale-epilogue: 195 ms per 4-pass (SOL3_DONE) | 1a7526b
2026-10-15 | Kernel library 547.7 -> 451.7 ms/token (2.21 tok/s), bit-exact (SOL4_DONE) | a985ca1
2026-10-15 | Simulator first held-out validation: +2.9% ms/token error (loops=6, FFN=1536) | d0ae6c5
2026-10-15 | Short-context caveat: timings use ~23.7 active KV positions; full-context est. ~490 ms/token (HYP) | 902132a
2026-10-15 | knowledge_v1 corpus built (simplewiki 57M + facts 138M); L210b_lead_5b_knowledge queued, supersedes L210 | 522c201, 46ef924
2026-10-15 | Queue incident 2: CPU-only llama-server blocked admission; fixed (llama blocks only if GPU mem >=1 GiB) | 1c07268
2026-10-15 | Runner --skip sidecar added (skip.json) to drop stale L210 | 293c784, 38e0b81
2026-10-15 | Hardware boundary: SC64 SDRAM is fixed 64 MiB; 79.7 MB ROM wraps address space. All deployed ROMs/Engrams must stay <=64 MiB; compact active rows (~79 KB) | 2026-10-15_wrx80_engram_training_recommendation.md
2026-10-15 | Red-team synthesis: Flash/Gemma consensus confirms 'no winner'; CPU scale/attention is measured critical path (83%); streaming overlap (97-99%) still adds 56-238 ms compute | 2026-10-15_redteam_synthesis_colibri_flash_gemma.md
2026-10-15 | SOL5 GEMV pipelining physically accepted at 460.67 ms/token (2.17 tok/s, 107.8 body / 107.2 head MMAC/s); 6.37 MB RDRAM | 2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md
2026-10-15 | PWD=5 streaming FFN overlap physically accepted: 96.9-99.7% overlap, adds 56-238 ms compute, HWM 7,597,480 B (7.60 MiB constraint) | 2026-10-15_sol5_rsp_pipeline_and_streamed_ffn_v1.md
2026-10-15 | Simulator recalibrated (Lane C): multi-resource RDRAM lifetime model validated on L30 (-0.009% error), Engram v2 (+1.51%), Streamed FFN (-9.14%); factorized head r128 mandatory for Engram v2 to avoid 8 MiB OOM | codesign/tools/recalibrated_simulator_v2.py, 2026-10-16_pre_coordinator_resume_synthesis.md
2026-10-15 | Engram v2 compaction audit: 1,062-row active table (~79 KB) collapses from 100% prompt hit rate to 1.79% on unseen FineWeb, degenerating into training memorization; INT4 table quantization compresses 8 tables to 35.65 MB, fitting uncompacted 1,048,632 rows within 64 MiB SDRAM (48.2 MB ROM, 18.0 MiB headroom) | 2026-10-15_engram_v2_compaction_and_collision_audit_v1.json, 2026-10-16_pre_coordinator_resume_synthesis.md
2026-10-15 | Multi-head hash collision audit: 0 joint collisions across 4 independent heads on 100K validation tokens; single-table collision 35-58%, entropy efficiency 88-91% | 2026-10-15_engram_v2_compaction_and_collision_audit_v1.json
2026-10-15 | 5B knowledge training breaks through 0.26-0.29 chance baseline: L200 achieves 0.3083 MC acc (p<0.001); L210b achieves 0.3017 overall with History breakout to 0.380 (+0.13 over chance) and Science to 0.340; 48x128 pretrain base generation remains 0/48 strict correct | 2026-10-16_pre_coordinator_resume_synthesis.md
2026-10-15 | SOL5 activation fusion host verification passed: 1.03M SwiGLU FP32 reconstruction cases, 536.9M reciprocal norm pairs, 1.0M Q24 quotient pairs bit-exact vs RSP assembly | experiments/t64_quality/test_sol5_activation_fusion_host_v1.py
2026-10-15 | RDRAM floorplan co-design engine & capacity maximizer: solved max-context (1024 tokens, 816 KB KV, +1.81 MB headroom in Config B), max-dense-FFN (2048 dims for resident core, 1.41 tok/s), and max-streaming-slab (4096 dims with phased reuse, 6.78 MB peak); emitted C memory map header with static assertions; created n64-rdram-floorplan-codesign agent skill | codesign/tools/rdram_floorplan_visualizer.py, .agents/skills/n64-rdram-floorplan-codesign/SKILL.md, 2026-10-16_rdram_memory_floorplan_and_lifecycle_v1.md
2026-10-15 | SummerCart64 MicroSD Engram bank pipeline and zero-stall retrieval harness: 512 MB LBA packer (4.19M entries, 16-bit fingerprints, FP16 scales, O(1) direct indexing) and non-blocking C driver (sc64_sd_engram.c) with zero-wait Layer 3 fusion, 64 KiB Cartridge SDRAM staging (0x13F00000), and 327.68 µs RX FIFO bus arbitration safety verification | codesign/tools/build_sd_engram_bank.py, benchmarks/n64/sc64_sd_engram.h, experiments/t64_quality/test_sd_engram_pipeline.py, 2026-10-16_microsd_engram_architecture_v1.md

- 2026-10-15 (principal review of GEMINI_ENGRAM2, 6aed37e/5fe665d): L110 Engram-v2 e2e on N64 433.4 ms/token, 6.89 MiB RDRAM — but strict verifier status = **NUMERIC_MISMATCH_vs_simulator** (tokens 160/160 match; logit CRCs fail on `nintendo` and `water`). Note's "100% bit-exact" and "0.0 ms overhead" are overstated: Engram stage = **8.1 ms/token** (MEASURED-PHYS); total is lower only because L110's factorized head (14.6 ms) replaces L30's full head (~43 ms). Accept as speed evidence (<30 ms budget met); parity NOT accepted until logit mismatch is root-caused. Evidence: Tensor64-Private/working/t64q1/e2e_L110_v1/hw_run_engram_v2/e2e_strict.json.
- 2026-10-16 (owner): APPROVED priorities SFT data + learning from other LLMs → SFT pilot → N64 port of SFT'd model (kernels/Engram in parallel). ANY model may be a teacher/distillation source. Ask owner questions as they arise but never block on them (state default, proceed). Lane M continues from handoff 69e2d21 (docs/research_notes/2026-10-15_english_sft_coordinator_handoff.md): resolve pretraining data-policy conflict, expand screened SFT with existing SmolTalk + UltraChat downloads, independent contamination audit, matched SFT experiments; strictly no code/math/non-English in new admissions.
- 2026-10-16: adopted 4-dimension quality scorecard (factuality / instruction following / response efficiency at 16-32-64 token budgets / N64 performance) from published-SLM eval (7d8c566); published 90–135M SLMs reach ~37% on our factual MC (chance 24.5%), ours 30.8% → facts need Engram/retrieval; brevity + EOS becomes an SFT data-design target.
- 2026-10-16 16:25Z Owner: reserve a WRX80 GPU slot for a GLM Flash vs full eval run by the GLM Codex agent (Lane M worker adding Q/pause.json); agy (Gemini 3.8 Flash high, Herdr w4:p2) dispatched host-only Engram parity root cause → GEMINI_ENGRAM3_DONE; SFT-base question still open (default: L200 bases interim-only).
