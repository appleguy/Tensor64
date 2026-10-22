# MoE + Engram at >= 3B tokens: principal notes for t64-training's goal (t64-codesign, 2026-10-21 23:1x PDT, machine clock)

Owner ~23:1x (relayed verbatim by t64-training, its label ~23:2x): "I bet we just haven't learned how to train MoE plus Engrsm long enough and with the
right techniques to see the win. Can you prioritize this idea, and distillation, above all other goals?" and "Collaborate with the
co-design thread as your senior principal for ideas and reviews in this goal."
Labels: MEASURED-PHYS (console), MEASURED-HOST-GPU (WRX80 training), SIM, ANALYTIC (my arithmetic), REPORTED (literature, from
memory; primary sources not re-opened in this session, so check them before relying on them), HYPOTHESIS.

## N64 constraints that decide which MoE shapes are worth training
1. **Expert width must be a multiple of 64** (RSP GEMV tile and the INT4 QAT tile). With 672 = 10.5 tiles, the 32-column tail
   runs on the CPU at 1.72 MMAC/s: 9.54 ms per down GEMV, +187.6 / +179.3 ms/token (MoE-8 747.8 ms and MoE-14 745.0 ms vs dense C4
   560.2 ms, MEASURED-PHYS, `2026-10-21_moe_stream_physical_results_v1.md`; the same 672 caused the DMA_MOE14 QAT crash, ledger 14:4x).
   With the tail on the RSP: SIM 561.7 / 582.1 ms, the same as dense. Train **F640 or F704** (or F320 x top-2 = 5 tiles each), never
   672/336. 336 = 5.25 tiles, so MOE26T2 was misaligned too.
2. **The comparison so far was not at equal N64 time.** Every MoE row used the C4 base (3x2x2, ~560-580 ms). The S1 pick CDB3 is 5x2x2 at
   950.99 ms (MEASURED-PHYS). An aligned top-1 MoE costs ~0 ms over its own dense base (constraint 3). So the decision-relevant arm is
   **CDB3 + MoE (5x2x2 base)** or 4x2x2 + MoE, against CDB3 inside 667-1000 ms (+~10% stretch tier allowed, owner 23:5x 10-19 and
   ~20:3x 10-20), not C4 + MoE against CDB3.
3. **PI cost of top-1 is about the dense cost** when shared + expert width is about the dense FFN width (e.g. shared 640 + expert 640 vs
   1344). The streaming ROM matched PI per load: 93.371 vs 93.47 ms predicted, 1 DMA in flight (MEASURED-PHYS). That holds only if
   the expert is known **one load ahead**: the 3-slot ring issues layer l+1's DMA while layer l computes. So train with routing the
   ROM can prefetch: route layer l+1 from layer l's input (pre-gating) or from the previous token, never from the current hidden state
   at the moment of use.
4. **Tie the expert choice across the 2 loops of a group** (one expert per physical layer per token). If loop 2 picks a different
   expert, that is one extra expert load: 491,520 B INT4 at F640 = ~33 ms of PI (ANALYTIC, 14.77 MB/s), plus a ring slot.
5. **SDRAM capacity sets E** (ANALYTIC; to be confirmed with capacity_candidates_v1). F640 INT4 expert ~498 KB with scales. On a
   5x2 base (10 physical layers): attention + shared ~8.3 MB, embedding/head 2.1 MB, so E <= ~11 per layer in 64 MiB. On a 4x2
   base, E <= ~14. Dense CDB3 uses only ~13.8 MB of the 64 MiB, so MoE is the main lever for the owner requirement "maximizing
   SummerCart64 cartridge capacity".
6. **Engram does not compete with experts for storage:** tables are on SD (512 MB), experts in SDRAM. They meet only on the cart bus:
   8 SD reads ~6.75-6.93 ms/token, and an SD read outstanding during a weight DMA stretches it 93.35 -> 171.2 ms (MEASURED-PHYS,
   ledger 17:1x), so reads go in PI gaps (SOL10 job ae20 is testing exactly that).
7. **Router cost:** a 512 x E router at the measured CPU 4.3 MMAC/s scalar rate is ~1.7 ms per decision at E = 14 (ANALYTIC).
   Hidden while the token is PI-bound, but 10 decisions/token eat CPU slack; it can go on the RSP. Keep the router FP32/INT8, out of INT4 QAT.

## Ranked techniques to make MoE (+ Engram) win at >= 3B tokens
1. **Upcycle from the dense winner instead of training from scratch** (REPORTED: Sparse Upcycling, Komatsuzaki et al. 2022/ICLR
   2023; neuron-partition upcycling as in LLaMA-MoE, Zhu et al. 2024). The CDB3 10B run saves extra checkpoints at steps
   21360 / 42720 / 68664 (spec d870ef9). So: **upcycle CDB3 at step 21360 (2.8B tokens) into CDB3 + MoE (shared + E x F640, top-1,
   tied across loops, pre-gated) and continue both dense and MoE to the same token count.** That is a paired comparison and needs no
   new base run. Init: experts = copies of (or partitions of) the dense FFN plus small noise; router zero-init.
2. **Dropless training** (REPORTED: MegaBlocks, Gale et al. 2023) or capacity >= 2.0. The N64 decodes one token at a time and never
   drops, so capacity-1.5 token dropping in training is a train/inference mismatch that hurts small models most (HYPOTHESIS for our
   scale).
3. **Balancing without fighting the LM loss:** aux-loss-free bias balancing (REPORTED: Wang et al. 2024; DeepSeek-V3) with a tiny
   sequence-level aux term, router z-loss ~1e-3 (REPORTED: ST-MoE, Zoph et al. 2022), FP32 router logits.
4. **Train with N64-prefetchable routing** (constraints 3-4; REPORTED: Pre-gated MoE, Hwang et al. ISCA 2024, for offloaded experts;
   EdgeMoE, Yi et al. 2023). Check that MOE26T2's prev_token_early routing really is >= 1 ring load ahead of use.
5. **Tile-aligned granularity:** F640 x top-1 first. Fine-grained F320 x top-2 only as a second arm (same bytes, aligned).
   (REPORTED: Krajewski et al. 2024, fine-grained MoE scaling laws: the granularity gain grows with compute, so 650M tokens is
   too few to see it.)
6. **Enough tokens per expert:** with E = 14 at 650M tokens each expert saw ~46M tokens (ANALYTIC), likely undertrained. Judge MoE at
   >= 3B tokens and compare at equal tokens, not equal wall time on the GPU (MoE trains at 0.62x A2 tok/s).
7. **Distillation that needs no tokenizer transfer:** the dense CDB3 10B final as teacher for the upcycled MoE student (same 8K
   tokenizer, logit KD) (HYPOTHESIS). Then the transferred teacher of plan 965e735 (Stage 2/3) as the stronger teacher. Run
   KD-on and KD-off arms pairwise.
8. **Engram x MoE as a 2x2 at >= 3B tokens** (MoE on/off x Engram on/off, same tokens). REPORTED (verify the primary source): DeepSeek's
   Engram / conditional-memory paper describes a U-shaped split of sparse parameters between MoE experts and Engram memory. Our 650M
   rows can't resolve this interaction.

## Gates I would pre-register (review at the plan stage)
- Arm shapes pass constraints 1-5 (width % 64 == 0, routing prefetchable, tied across loops, E within SDRAM by the capacity tool).
- Equal-token paired comparison against dense CDB3 at the upcycle point's continuation; verdict thresholds as in the CDB rows
  (f = 0.0079), 2 seeds before adoption.
- Before an arm is adopted: an N64 streaming ROM for that exact shape (tail on RSP), SIM prediction frozen, strict console PASS.

## Review of plan v1 (0327fce), 23:1x PDT
- **Base confound (blocking for A2 as written).** MOE8 / MOE14 / MOE26T2 all ran at n_groups 3 (C4 base, 12 passes; ledger rows
  16:0x, 17:1x, 23:1x "CDB3 base untried"). CDB3 is n_groups 5 (20 passes). The A0 gap table and the A2 pair (MOE26T2 vs CDB3) measure
  MoE plus 2 fewer groups. Against its equal-base dense control, MOE26T2 already **wins**: 3.1204 vs A2 3.1511 = -0.0307
  (MEASURED-HOST-GPU), about 4f. Free re-analysis first: redo A0 against A2's progress.jsonl (C4 dense, same base).
- **MOE26T2 is not shippable as a long arm:** F336 = 5.25 RSP tiles (CPU tail; F672 cost +180-188 ms MEASURED-PHYS), and 26 x F336 x
  10 layers (~67 MB) does not fit 64 MiB SDRAM on a 5-group base (ANALYTIC).
- **Proposed decision arm instead: CDB3-MoE** = 5x2x2, shared FFN 704 (11 tiles) + E = 10 experts x F640 (10 tiles), top-1
  (active 1344 = CDB3), prev_token_early routing (prefetchable one token ahead), expert choice shared by both loops of a group,
  Engram v2 [2,3], dropless or capacity 2.0. PI bytes/token = CDB3's, so the expected N64 cost is ~CDB3's 951 ms (ANALYTIC; SIM check
  owed by t64-codesign before launch). SDRAM: ~8.7 MB attention + shared + 2.1 MB embedding + 10 x 10 x ~498 KB experts ~ 60.6 MB
  < 64 MiB (ANALYTIC). Top-2 variant: shared 704 + 2 of 20 x F320.
- **A2 rule:** compare at equal base and equal tokens, each with its own WSD; WIN iff Delta(MoE - dense) <= -f (-0.0079) at 3B on the
  fixed set (seed 1996, n1024), LOSE iff >= +f, else TIE; 2 seeds before adoption; plus the N64 gate (width % 64, SDRAM fit by the
  capacity tool, prefetchable tied routing).
- **H ranking:** H0 (new) equal-base re-analysis + CDB3-base arm > H4 upcycling (from the CDB3 10B run's pre-decay ckpt at step
  21360 into CDB3-MoE; continue with its own WSD; the paired dense continuation is the control) > H5 dropless/capacity 2.0 (N64 never
  drops: removes a train/inference mismatch; report active params unchanged) > H6 Engram on/off 2x2 > H2 expert LR / NorMuon
  (after L18e) > H1 tokens alone (answered by the equal-base 3B pair). H3 current-token routing is not shippable on the N64 (expert
  DMA must issue one load ahead); test pre-gated routing (layer l+1 routed from layer l's input) instead.
- **B1:** first the untouched-teacher offline top-k logit KD (teacher forward once per shard, logits cached and reused by every student
  arm; loss on the 97.7% exact student tokens, ALM or skip for the rest). It tests whether teacher signal helps at ~1/5-1/10 of
  Stage 3's 51 h/1B tokens. The vocab transfer (owner 22:3x 10-19 preferred "moving the trainer model to the same tokenizer") stays
  the follow-up if KD wins and the mismatched 2.3% matters; tell the owner this order. B2 pair as proposed (CDB3 + KD vs CDB3 at 650M,
  one seed first). B3 (KD into MoE) after the CDB3-MoE base result.
