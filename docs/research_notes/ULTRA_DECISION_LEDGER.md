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
