# Tensor64 / Ultra: asymmetric recurrence and tokenizer CUDA follow-up

Date: 2026-10-12. Training exclusively on native WRX80 CUDA. Mac Pro is inference, N64 and repository-only. No production tape or historical checkpoints touched.

## New output-first evidence

G10 completed 80k steps (655.36M tokens), QAT final, with both final and latest.pt rehashed independently against receipts. Final SHA256: 1370948cf794b432db06f8029a2f7dd064fb882878de70ba8b6b7801b615a781. Latest SHA256: 2096589dcce8b24e045d4182b09fdc0f3124f1c5ac91697502648fd0bd2a0aa0. Exploratory FineWeb NLL 3.7580 and legacy persona 35.2; not independently gold-certified.

Actual 64-token CPU generation from the completed CUDA-trained G10 QAT checkpoint, temperature .7/top-k 40/seed 1996, saved privately at T:\\z-scratch\\t64q1\\runs\\generation_snapshots_G10_20261012_v2.json. The assistant greeting wanders into Socket 7/Slot 1 motherboard discussion; Expansion Pak response invents IRQ56s and incoherent computer collaborations; cartridge-vs-CD response is nonsensical; Zelda story starts with a generic girl and ignores Zelda. This is not satisfactory instruction following, factuality or N64 embodiment. Earlier G8/G9 CPU64 samples are at T:\\z-scratch\\t64q1\\runs\\generation_snapshots_G8G9_20261012_v1.json and show similar hallucinations. Future completed checkpoints must produce longer blind samples before loss-only ranking. Do not train on locked persona/style/embodiment eval prompts.

G11 at last check was 54k/80k; its final checkpoint NOT verified. The seven-arm v5 native CUDA Engram/depth/MoE queue waits for both G10 and G11 complete receipts, 80k steps and independently rehashed final/latest weights.

## Implemented asymmetric [4,5] recurrence

Opt-in T64CSConfig.loops_per_group=(4,5), n_groups=2, n_physical_layers=2, loops=5, kv_share_loops=True gives 18 effective layers and only four unique physical blocks. New step and optional zero-init embedding reinjection-gate indexing uses group prefix offsets. Legacy omitted/None configuration is bit-identical to old 2x2x3, and explicit [3,3] is bit-exact. Invalid per-group counts fail closed. Tests cover full forward/backward with QAT, deterministic group indexing, gradient/gates, shared 256 KV, and unchanged core streaming.

At width512, FFN1792, heads8, KV heads2/head64: G8-like 12 effective 2x2x3 and C18 [4,5] both transfer 8,982,528 bytes/token and allocate 262,144 bytes for 256-token hot KV. Estimated model MACs/token rise 47,185,920 to 68,419,584. Physical-anchored PI-only upper bound at 11,980,890 bytes/sec is 1.3338 tok/s for both; current-kernel analytical compute-limited estimate declines from 1.1942 to 0.8076 tok/s. These are not physical decoder speed claims. More passes may aid quality but can miss the user's desired 1.0–1.5 tok/s without faster execution or adaptive early exit.

Create-only v6 Windows queue after v5, experiments/t64_quality/run_cuda_asymmetric_18step_v6.py, verifies all seven v5 studies/canaries SHA final/latest first, then sequential C12 2x2x3, C18 2x2x[4,5], C18 plus zero-init embedding reinjection. Every arm: 48-step QAT canary then 20k steps x8192 tokens/step = 163.84M tokens. Uses current frozen Windows source hashes/seed and strict CUDA/inference VRAM preflight. No Mac training, no duplicate trainer, no checkpoint overwrite.

## Completed WRX80 CPU tokenizer audit

Frozen 8192-token ByteLevel BPE SHA256 1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66. Built four isolated versioned 4096, 6144, 8192 and 12288 ByteLevel BPE candidates from 3400 training-only windows redecoded from frozen 8k train memmaps. No validation or held-out text in fitting. This is a source reconstruction proxy, not raw-document clean-tokenizer training. All candidates losslessly roundtrip retro, dialogue, technical, dates, emoji, Japanese/Korean. New tokenizer files kept private and original immutable.

| Tokenizer | UTF-8 bytes/token | Idealized MB PI data per UTF-8 output byte |
| --- | ---: | ---: |
| New 4K | 2.1748 | 3.644 |
| New 6K | 2.2954 | 3.683 |
| Existing frozen 8K | 2.3847 | 3.767 |
| New 8K | 2.3711 | 3.788 |
| New 12K | 2.5383 | 3.955 |

These figures hold the current G8 core INT4 transfer traffic fixed, swap the tied width512 vocabulary/head scan cost, then divide by static test UTF-8 bytes/token. The 4K proxy reduces idealized PI bytes/UTF-8 output byte by about 3.25% versus existing 8K, but actual quality, model convergence and physical head kernel are not measured. Static multilingual fixtures bias the aggregate; see per-domain data at docs/research_notes/2026-10-12_tokenizer_4k_6k_8k_12k_private_proxy_audit_v1.json. Raw candidate tokenizers remain private under T:\\z-scratch\\t64q1\\runs\\tokenizer_pareto_20261012_v1. Do not replace tokenizer until clean raw training documents can be retokenized and matched CUDA models trained.

## Highest-value next iteration

1. Verify G11 final/latest SHA and show its 64–128 real generated-token samples, not just NLL. Compare G10/G11 equal training budgets and source pins on independent source-family checks.
2. Run queued v5 first (CUDA-only hashed Engram/no-Engram, 12/18 recurrence with input reinjection, resident dense vs MoE), then v6 asymmetric depth models after all prior SHA checks. Validate source/QAT at each gate.
3. Test causal Engram retrieval with a separate exact-key zero-residual native CUDA implementation and realistic off-cart sector-hit/bandwidth census; hashed Engram alone does not establish Engram effectiveness.
4. Evaluate 4K vs 8K under matched retokenized CUDA LM pretraining and clean rights-admitted source documents, including instruction/persona and character throughput, without training on locked eval.
5. Physically validate true 256KiB tiled group prefetch overlapped with production RSP INT4 GEMV, total N64 RDRAM high-water, and end-to-end decoder tokens/sec; measure CPU/RSP contention before claiming 18 effective steps meet speed target.

## Optional FFN slimming for 1.5 tok/s PI gate (not trained)

The static width512/4-unique-layer/[4,5]-pass FFN sweep at pinned 8k vocab found FFN1792 streams 8,982,528 bytes/token (PI-only ceiling 1.3338 tok/s), FFN1472 7,991,808 bytes/token (PI-only 1.4991, narrowly below 1.5), and **FFN1408 7,793,664 bytes/token (PI-only 1.5372)**. With FFN1408 the modeled CPU/RSP current-kernel ceiling remains just **0.864 tok/s** versus 0.808 FFN1792 due to 18 compute steps. Therefore FFN1408 is a valuable matched-quality training candidate and possible PI-budget admission, but NOT a demonstrated 1.5 tok/s decoder. Next test an 18-step [4,5] FFN1408 CUDA control alongside FFN1792, and optimize RSP/CPU scheduling, not merely transfer bandwidth. Full numeric report: 2026-10-12_asymmetric18_ffn_width_PI_compute_frontier_v1.json.
