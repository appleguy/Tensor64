# Whole-machine resource sweep v1: MoE on SC64 SDRAM and attention variants (SIM)

2026-10-21 12:3x PDT, t64-codesign. Owner asks: 12:1x "think harder about how to meet my owner requirements (fully utilize SDRAM,
PI bus, CPU and RSP available compute) ... Let me know if you run into intrinsic tradeoffs. Run simulator." and 12:2x "Where are we
on attention mechanisms, should we do experiments there? ... a better way to use the compute-rich machine VS more recurrent loops?"

Tool: `codesign/tools/resource_codesign_sweep_v1.py` (hypotheses H-LIN, H-ROUTER, H-ATT in its docstring). Output:
`/Volumes/NVM/Tensor64-Private/working/resource_sweep_v1/resource_sweep_v1.json` (sha256 293f6c4f...6fae).
Label: **SIM** = x5 v6 phase model (MEASURED-PHYS constants, held-out on the console for the dense G x R shapes), with per-layer
DMA and CPU+RSP time scaled linearly in active streamed params through the two measured widths (F1024, F1344). Reproduces the
console: C4 579.8 vs MEASURED-PHYS 579.0, CDB1 767.1 vs 765.2, CDB2 783.3 vs 777.9 ms. MoE and attention rows are extrapolations.

## Where each resource stands at C4 (3 groups x 2 layers x 2 loops, F1344)

| Resource | Use | Binding? |
|---|---|---|
| PI bus | 96.7% busy (6 layer loads x 93.4 ms) | yes: ~68 ms per extra MB of active weights per token |
| CPU+RSP | 89.2% busy, serialized | partly: only ~1/3 of extra per-pass compute shows (below) |
| RDRAM | 7.51 of 7.60 MB strict (84 KB free; stretch tier +760 KB) | yes for anything that grows the ring slot or KV |
| SC64 SDRAM | 29% of 64 MiB | no: the idle resource |
| SD | 84% of 512 MB (Engram 12x) | ~1.19x more rows max |

Compute-slack curve (SIM): adding d ms to every layer pass at C4 shows only ~1/3 in the token time up to d = 6 ms
(+72 ms of compute per token -> +24.6 ms), because only the last group's passes and the head sit after the last PI load; past
~6 ms per pass compute becomes the critical path (d = 10: +120 -> +65 ms). CDB1 hides 3/4 up to 6 ms per pass.

## Intrinsic tradeoffs

1. PI bytes per token are the currency. Every way to make the model bigger per token (wider FFN, more groups, more KV heads,
   shared FFN + an extra expert) adds bytes and costs ~68 ms/MB. The PI cannot be "used more"; it can only carry better bytes.
2. The only way to use the idle SDRAM without spending PI time is to store more weights than each token reads: routed experts.
   At C4's PI bytes the SDRAM caps the pool at ~100M stored params (shared F672 + 1 of 14 x F672 experts, 93% of SDRAM), 5x the
   dense 20.5M, at +4.6 ms (router on the CPU; ~0 on the RSP). Whether stored-but-sparse params buy quality is the open question:
   MoE trailed its dense control in every trainer run so far (W5D 50M: best arm 4.1522 vs dense X0 4.1275; C2 650M: +0.0558), with the top-1 router-gradient bug
   (fixed by `moe_top1_raw_gate`) present in all of them.
3. A full F1344 shared FFN plus routed experts does not fit: +411 ms/token (shared F1344 + 1 of 4 x F1344, SIM) and RDRAM +3.0 MB over the strict limit,
   because the ring slot holds one whole streamed layer. Any active-bytes increase also grows the 3 ring slots.
4. Compute is cheapest when it uses no weight bytes: attention over the KV cache, Engram v2, and per-loop work hidden in early
   groups. Loops are the most expensive way to spend compute: a loop re-runs every pass (CDB2 +199 ms MEASURED-PHYS, no quality gain at 650M).
5. Attention extras cost RDRAM, not PI (except more KV heads, whose K/V projections are streamed weights). RDRAM, already 99%
   full, is the real limit on attention.

## Candidates (SIM ms/token, SDRAM %, RDRAM vs strict)

| Candidate | Active / stored params | ms | PI % | CPU+RSP % | RDRAM vs strict | SDRAM % |
|---|---|---|---|---|---|---|
| C4 dense | 20.5 / 20.5M | 579.8 | 96.7 | 89.2 | -84 KB fits | 29 |
| MoE shared 672 + 1 of 8 x F672 | 20.5 / 63.9M | 582.5 | 96.4 | 89.9 | fits | 64 |
| MoE shared 672 + 1 of 14 x F672 | 20.6 / 101.1M | 584.4 | 96.1 | 90.4 | fits | 93 |
| MoE shared 672 + 2 of 26 x F336 | 20.6 / 94.9M | 588.4 | 95.7 | 91.4 | fits | 88 |
| MoE routed only 1 of 8 x F1344 | 20.5 / 107.2M | 582.5 | 96.4 | 89.9 | fits | 98 |
| MoE shared 1344 + 1 of 4 x F1344 | 32.9 / 70.1M | 990.5 | 99.3 | 81.7 | +3.0 MB OVER | 68 |
| CDB1 (4 groups) dense | 26.0 / 26.0M | 767.1 | 97.4 | 87.9 | +2 KB stretch | 34 |
| CDB1 + shared 672 + 1 of 10 x F672 | 26.0 / 100.3M | 770.8 | 97.1 | 88.8 | +10 KB stretch | 92 |
| Attention: head-wise output gate | 20.5 / 20.5M | 582.5 | 96.3 | 89.9 | fits | 29 |
| Attention: per-loop K/V | 20.5 / 20.5M | 582.8 | 96.1 | 90.3 | +113 KB stretch | 29 |
| Attention: context 256 | 20.5 / 20.5M | 596.1 | 94.0 | 95.1 | +113 KB stretch | 29 |
| Attention: 8Q/4KV | 21.3 / 21.3M | 603.7 | 97.3 | 88.7 | +311 KB stretch | 30 |
| Attention: 8Q/8KV (MHA) | 22.9 / 22.9M | 651.6 | 98.4 | 87.8 | +1.1 MB OVER | 31 |
| C4 + real Engram v2 compute (SIM upper) | 20.5M | 591.5 | 94.7 | 91.4 | fits | 29 |

The head-wise gate time (0.5 ms per pass) is an assumption; its weights are 512 x 8 per layer.

## Attention status

Trained so far: GQA 8 query / 2 KV heads, head_dim 64, K/V shared across loops (`kv_share_loops`), decode context 128 on the
console. No attention variant has been trained in the G2 era (prior-art note 2026-10-19 s"Short-context attention / GQA": no
evidence it is the bottleneck, but no ablation either). On the N64 the attention core is ~4.1 ms of a ~39 ms layer pass
(MEASURED-PHYS asoft constants), so attention variants are the cheapest way to spend compute; RDRAM limits them.

## Not covered

No MoE or attention-variant shape has run on the console; an MoE pick needs the MoE-streaming probe (owner "Yes, after SOL11")
before a long run. Router on the RSP, CPU-RSP overlap (W7) and INT3 experts are not modeled.
