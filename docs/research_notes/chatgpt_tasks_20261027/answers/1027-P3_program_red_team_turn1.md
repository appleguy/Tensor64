<!-- ChatGPT Web (GPT-6 High) output, copied UNMODIFIED 2026-10-27; a PROPOSAL; probabilities are its subjective hypotheses. Source: AI_Agent_Runtime/state/zd/20261027-040656-726b/ -->

# Tensor64 adversarial review: decision handoff, 2026-10-27

Scope: read-only inspection on Mac Pro. No GPU, cloud, WRX, N64 console, SC64, private asset, or heavyweight model operations. Primary lane: Co-design and Validation / Models and Quality boundary. Expanded analysis and reasoning appear in the ChatGPT response.

## Ranking and probability interpretation

All probabilities are HYPOTHESIS subjective ranges conditional on pursuing the present plan without first repairing the stated gaps. They are not calibrated, not independent, and cannot be added.

1. QUALITY FAILURE, HYPOTHESIS 60–85%. The 16K tokenizer leaves a reported HOST-CPU 14.48% of student positions without native teacher states; 0.010 global bits-per-byte gain from only those positions requires ANALYTIC 0.258 bits per uncovered row. The Dory proxy T0 transplant lost HOST-CPU 0.369 BPB over native on 16 documents. P1 projected real-text mass and top-k fidelity are unmeasured. The rank-128 head has no trained quality verdict; the final candidate combines low rank, top-1 early/detached MoE routing, INT4 QAT, and Engram. Cheapest early test: CPU-only exact tokenizer byte-boundary and projection-mask report, then, only after training is resumed, a short matched CE rank-128 versus dense head screen and C versus P student trial with clean shared-byte evaluation. Avoid claiming quality from teacher perplexity.

2. INVALID OR BLOCKED KD VERDICT, HYPOTHESIS 55–80%. The independent leakage review is HOLD, with three reproduced blind spots: NFC/exact whole-document fingerprint misses normalization collisions; first-user-turn-only SFT check; unscanned final pretraining window. Existing source candidate still uses incompatible old tokenizer IDs and must be re-encoded with Lightning 16K. The native writer is not qualified. TOP-64 needs 259 B per attempted position, not 131 B; for 200,015,872 attempts, ANALYTIC 51.804 GB per seed. IQ4_NL mixture peak 20,789 MiB against 21,504 MiB gate is a design prediction with 715 MiB margin, not a runtime pass. Cheapest immediate test: persistent S1–S3 fixes, exact selected-root and Stage A/B rerun, paragraph/subspan audit, 16K byte roundtrip/replay, offline quant tensor inventory and native cache contract. Full-softmax mass/top-k and quant KL await owner permission and WRX admission.

3. PHYSICAL SPEED/CAPACITY FAILURE, HYPOTHESIS 40–70%. SIM-TICK 2-loop A2 stand-in wall is 947.242 ms/token with 933.281 ms/token PI-busy, neither a production Engram nor real full-model console test. SIM-TICK rank-128 16K RDRAM estimate 6,431,136 B is from a different dense head transform. PHYS FFN1344 control high-water was 8,126,704 B, 671,824 B above builder estimate. Real student memory lifetime, SD throughput and banked storage map are unknown; physical M>1 kernel is blocked on console power cycle. Cheapest current test: CPU-only exact candidate ROM/SD/RDRAM lifetime accounting and Tick event-domain sensitivity; first decisive later test is one strict target-shaped physical M=1 run before batching claims.

## Independent ABI/storage finding

The draft architecture JSON defines Engram v2 orders [2,3], four heads, d_head 64, prime-rounded rows 1,179,649 and 1,966,123, with INT4 rows and fp16 scale. Source experiments/t64_quality/engram_v2.py §byte_report gives 12,583,088 rows, 805,317,632 table parameters, and 427,824,992 deployed bytes = 408.006 MiB, all ANALYTIC. Eight lookups per token fetch 272 actual row bytes or eight 512-byte SD sectors (4,096 requested bytes without clustering/cache). Thus Engram alone exceeds the 64 MB direct ROM envelope; this specific spec uses a microSD table accounting path and requires random-I/O proof or an explicit alternative extended bank map. At FP32, table checkpoints occupy ANALYTIC 3,221,270,528 B; a conventional fully dense FP32 weight+gradient+two Adam-moment allocation could require ANALYTIC 12,885,082,112 B for Engram alone before trunk, runtime and activations. Actual allocation is UNMEASURED. The expert pool alone is 5 groups x 2 unique blocks x 10 experts x 3 x 512 x 640 = 98,304,000 weights (ANALYTIC); saying about 90M must specify whether tables, head, trunk, routers and embeddings are excluded.

The draft use_engram=false flag is NOT a defect. Verified code experiments/t64_quality/t64cs_hybrid.py:407-411 constructs EngramV2 whenever engram_v2 is present and requires the legacy use_engram flag to be false. Do not reopen this resolved nonissue.

## One settled decision to reopen

Reopen exclusivity of the MoE+Engram architecture, while preserving it as the owner-selected champion. Require one matched simple dense/shared-loop comparator and a rank-128-versus-dense quality upper bound. Show a clean student BPB/factual win and physically viable size/latency before committing all training and cache to the costly champion. Top-1 routing, 512-token context, and QAT only for the final 15% of updates are other unproven deployment-specific choices, not necessarily defects.

## Missing measurements

Frozen high-quality definition beyond 0.010 BPB KD gain; clean domain/source-cluster uncertainty; aligned versus unaligned gold NLL; projected and excluded probability mass (p05, p50, p95); top-k tail KL/gradient bias; quant-vs-BF16 logit KL and native scorer checks; paired student CE/KD with seed and source clustering; Engram row-touch/collision/gradient/utilization and ablation; top-1 router entropy/misses; actual 16K train corpus unique bytes and effective epochs; QAT final INT4 parity; exact physical peak-live RDRAM and cartridge/SD image; M=1 end-to-end calibrated event utilization and long-answer stable tok/s; M>1 production kernel and acceptance.

## Next order

Keep leakage HOLD and paused stages. CPU-only: rerun S1–S3 on selected roots/panels; freeze 16K byte-preserving re-encode and replay; audit candidate geometry, Engram storage and peak-live RDRAM; prepare teacher projection/quant correctness gates. When authorized: quant fit plus BF16 parity -> small native scorer/cache and top-k fidelity -> paired CE/KD and head/Engram ablations. Once console power-cycle clears: strict full-shape M=1 capture -> separate M>1 kernel/acceptance test. No repository modifications or commits performed by this review.

## Evidence locations

docs/USER_REQUIREMENTS.md §1–4; docs/CURRENT_PROGRAM_STATUS.md mission/P0/P1; docs/research_notes/ULTRA_DECISION_LEDGER.md 2026-10-25/26 teacher selection entries; docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md §§1–7; experiments/teacher_transfer_v1/lightning16k_freeze_packet_draft_v1.md (all sections); experiments/teacher_transfer_v1/lightning16k_cache_control_plan_v1.md (cache/gates); experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json; experiments/t64_quality/t64cs_hybrid.py:407-411,768-862; experiments/t64_quality/engram_v2.py:239-260; codesign/event_sim/multiposition_v1/RESULT.md (verification/limits); docs/research_notes/2026-10-26_tick_ffn1024_1088_console_result_v1.md (verdict/RDRAM accounting); /Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-030203-894f/independent_leakage_review.md (six findings and three synthetic tests).

RESULT: Independent ranked risk review with table-capacity arithmetic, invalid/noninvalid config reconciliation, earliest tests, outstanding unknowns and decision. No tests run; no source changed. STATUS: DONE.
