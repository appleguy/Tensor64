# Engram v2: diagnosis of the legacy module and design (2026-10-14)

Labels: MEASURED = from recorded runs or code executed here; ANALYTIC = arithmetic from code/config; HYP = untested.

## 1. Why the legacy Engram hurt (`HashedEngram`, `t64cs_hybrid.py`)
Evidence: post-hoc ON/OFF ablation on 12k-step F1/F2 checkpoints (CPU, INT4 QAT preserved, 8x256 FineWeb): ON is **worse** than OFF by +0.082 / +0.075 (F1, seeds 1996/2026) and +0.104 / +0.089 (F2) NLL (MEASURED, `2026-10-12_tensor64_overnight_verified_frontier_and_next_runs.md`). Matched 600-step replay (1.3M-param models): FineWeb NLL none 6.6953, hashed 6.7040, exact-key 6.6736; Pan Docs none 6.667 vs exact 6.694 (MEASURED, `..._engram_full_lm_corrected_mps_600steps_v1.json`).

Implementation facts (MEASURED from code) and consequences:
- **Tables**: two (bigram, trigram), 524,287 rows (Mersenne prime) x 256 dims each = 268M params (1.07 GB fp32), **one hash head**, hash = (t*A) & 2^32-1 XOR ... then `% slots` (no final mixer).
- **Init**: tables N(0, 0.02), then `mem_norm` RMSNorm to unit RMS, `k_proj` std 0.02, **v_proj std 0.02/sqrt(2*n_steps) (not zero)**. ANALYTIC: RMSNorm rescales untrained tiny rows to unit scale, so for 12 steps v has std about 0.0041*sqrt(512)=0.09, gated at ~0.5 -> ~0.05 injected noise vs token-embedding std 0.02. The module starts as a noise source, not identity.
- **Gating**: sigmoid(RMSNorm(h).RMSNorm(Wk e)/sqrt(d)), scalar per token, same idea as the paper; no conv, no hit/presence signal. Gate mean init ~0.5.
- **Insertion**: after effective step 0, once. Fine (paper: early layers best).
- **Optimizer**: dense fused AdamW (0.9, 0.95), tables weight decay 0, lr x5 (matches paper); global grad-clip 1.0 shared with the whole model. ANALYTIC: dense Adam normalises per-element steps, so a row seen once moves about one full LR; unseen rows still drift on momentum.
- **QAT**: k/v projections INT4 tile-QAT, **tables not quantised** (footprint assumes fp16 rows: train/deploy gap).
- **Rows vs tokens**: 12k steps = 98.3M tokens -> 98.3M/524,287 = 188 visits per row on average (ANALYTIC), but token n-grams are Zipfian. HYP: distinct trigrams in 98M tokens are tens of millions, so each trigram row averages dozens of unrelated n-grams (load factor >>1, single head). Bigram space (8192^2 = 67M) is also overloaded. Unseen validation n-grams land on rows trained for other n-grams and are returned as confident vectors (RMSNorm). The gate sees only h vs k, with no way to know a row is junk.
- **Matching**: not param-matched (+268M params, 0 extra compute); ON/OFF was a same-checkpoint ablation, which only says the trained pathway is net-harmful on this data, not that Engram cannot help.
- **Confound (HYP)**: `2026-10-12_dual_host_mps_integrity...` found MPS 64-bit hash arithmetic differed from CPU in 97-99% of sampled slots. The ablation ran on CPU; if F1/F2 trained on MPS before the fix, train/eval buckets differed. Treat the 0.075-0.105 as historical, not as an architecture verdict.

## 2. Primary-source check (arXiv 2601.07372, "Conditional Memory via Scalable Lookup"; deepseek-ai/Engram README)
Verified from the PDF text: tokenizer compression (NFKC/lowercase, -23% vocab at 128k); n-gram orders 2..3; **K distinct hash heads per order**, prime-sized tables, multiplicative-XOR hash; e_t = concat over orders and heads (d_mem); k = W_K e, v = W_V e; gate = sigmoid(RMSNorm(h).RMSNorm(k)/sqrt(d)); output Y = SiLU(Conv1D(RMSNorm(gated v))) + gated v, conv kernel 4, dilation = max order; **conv params zero-initialised**; Engram-27B at layers 2 and 15, 8 heads, d_mem 1280; embeddings Adam with **5x LR, no weight decay**; best single layer = 2 (early); Engram takes 74.3% rho of sparse budget. The README gives no hyper-parameters. Not copied: tokenizer compression (HYP: helps ~23% fewer keys; our 8k vocab less so), conv, multi-branch gates. We zero-init W_V instead of the conv so the module is an exact identity at step 0 (our deviation).

## 3. Engram v2 (`experiments/t64_quality/engram_v2.py`)
- Keys: exact int64 hash of token ids only, orders (2,3), K heads, per-(order,head) odd multipliers from splitmix, final mixer, prime moduli. CPU evaluation for MPS. Left-context continuation tested equal to full-sequence hashing; golden values pinned in tests.
- Rows: d_head per row (default 64) fetched and concatenated: d_mem = orders x K x d_head.
- No RMSNorm on raw memory; W_K normal(0.02); **W_V zero** (identity at init, tested: logits bit-identical to model without Engram); gate as paper; INT4 tile QAT on W_K/W_V.
- Row QAT: symmetric per-row INT8 (or INT4) fake quant with STE on fetched rows only; fp16 row scale counted in bytes.
- Optim: tables in the existing engram param group (wd 0, `--engram-lr-mult`, default 5); hook in `train_t64cs.param_groups` matches `engram.tables.`. Dense Adam kept (sparse optimizers not combined with fused AdamW; HYP: untouched-row drift is minor).
- Hook: `engram_v2` dict field in T64CSConfig (default None -> state_dict and logits byte-identical to HEAD, verified for legacy-off and legacy-on configs). Insert at `engram_after_step` (job uses 0: with kv_share_loops, loop-0 K/V of layers 1-2 are cached after the injection, so only early injection feeds the shared K/V).
- Telemetry (training log scalars): `engram_v2_gate_mean`, `gate_hist0..7`, `touched_frac` (rows ever updated, buffers persisted in checkpoint), per-order `touched_frac_o{n}`, `collision_single_head_o{n}`, `collision_all_heads_o{n}` (linear-counting estimate of distinct keys n = -M ln(1-f); P(shared slot) = 1-exp(-n/M), product over heads, independence assumed).

## 4. N64 / cartridge accounting (ANALYTIC)
Job spec: orders (2,3), K=4, d_head 64, INT8, rows 98,304 (bigram) and 163,840 (trigram) -> primes 98,317 / 163,841 per head.
- Table params 67.1M; deployed 69.2 MB (66 B/row incl. fp16 scale); with INT4 rows 34 B -> 35.7 MB.
- **Bytes fetched/token** = orders x heads x (d_head x bits/8 + 2) = 8 x 66 = **528 B** (INT8), 272 B (INT4). SD is sector-granular: 8 x 512 B = **4 KB** actual traffic; at 793 us/slot read (`SD_SLOT_READ_SEC`) about 6.3 ms/token if serial, versus ~667 ms token budget. Limit of 8 KB/token allows up to 16 sector reads (e.g. K=8) or 256-512 B rows.
- **Prefetch**: indices depend only on token ids (current plus 2 previous). Rows for position t are computable the moment token x_t is sampled/emitted, so the SD reads overlap the embedding and the first block (injection after step 0) and the whole PI-idle window; no routing dependency (unlike MoE).
- Params: +0.52M resident (W_K, W_V 512x512 INT4 ~0.26 MB) + 8 x 64 gather MACs trivial; RSP cost about 0.5M MAC/token for the two projections.

## 5. Queue job and resources
`queue_long_v2_append_wave4_engram.json`: **L110_resident_core_engram** = L80 arch (1 group, 3 phys, loops 4, ffn 1024, d512, head_rank 128, INT4) + engram_v2; queue recipe identical (7630 steps, 1.0B tokens, seed 1996); eval = 48x128 English facts. Baseline: L80_resident_core_head128. Model 79.6M params (67.6M Engram).
- GPU (ANALYTIC): tables fp32 0.27 GB + grads 0.27 + Adam 0.54 = ~1.1 GB on top of the ~10 GB trainer; fits 24 GB.
- Checkpoints: fp32 0.32 GB per no-opt file; queue uses `--keep-ckpts 4`: 4 + final + latest.pt (x3 with Adam state) = ~2.5 GB, under the 3 GB limit on T: (14 GB free).
- Verdict rule: judged only on the 48x128 factual items versus L80 (and L20/L100 as context); NLL is secondary. If no factual gain, rows/heads/d_head are the sweep axes (K=8 stays within the 8 KB cap).

## 6. Tests
`test_engram_v2.py` (Mac CPU, 7 tests): default state_dict and logits identical, zero-init identity, gradient flow after V moves, hash determinism/range/causality/left-context/golden values, telemetry and byte accounting, row fake-quant levels.
