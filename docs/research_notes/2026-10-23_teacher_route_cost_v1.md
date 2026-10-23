# Flash-Next teacher route cost: what the 309 tok/s measurement implies

2026-10-23 PDT, t64-codesign. Inputs: host diagnostic MH-ADM-20261023-01 (MEASURED-HOST-MAC: 241,731 teacher tokens in 782 s = 309 tok/s, 1,271 windows ≈ 190 tokens each, 0.615 s/window, M2 Ultra 192 GiB); snapshot 34ae535f config.json and safetensors headers (FILE FACTS); the roofline lines are ANALYTIC and untested.

## File facts (4-bit MTPLX snapshot, 107.1 GiB; 48 layers, 512 routed experts, top-10 per token, hidden 2560, 6B active of 125B)
| Group | GiB |
|---|---|
| routed experts (switch_mlp) | 70.3 |
| n-gram table (20M entries, lookup only) | 29.8 |
| attention / linear-attn + shared expert + embed/lm_head + PLE + other | 4.6 |
| MTP head / vision tower | 1.6 / 0.8 |

## What follows
- **A 4090 route is not a drop-in.** About 5 GiB of dense weights fit in 24 GB; the 70 GiB of experts and 30 GiB n-gram table would need ≥105 GiB of host RAM plus a runtime for `qwen4_exp`. The only runtime seen so far for this architecture is Transformers (original bf16 checkpoint) and the Apple-only MTPLX snapshot, so no 4090 route is qualified. WRX should confirm host RAM and runtime support before spending a slot.
- **Why 0.615 s/window looks inefficient (ANALYTIC).** A 190-token window selects 1,900 expert slots per layer over 512 experts, so ~97% of experts are touched: each window reads about the whole 70 GiB. At M2 Ultra's ~800 GB/s that is ≥0.09 s; compute at 12 GFLOP/token is ~2.3 TFLOP/window, a similar order. The floor is therefore roughly 0.1–0.2 s/window, so perfect efficiency would give 3–6× and batching several windows per forward (same expert reads, more tokens) is the first thing to test. 37 h per 50M tokens would become roughly 6–12 h at best; 650M stays out of reach on this route.
- **Dense 27B control is not cheaper per token.** ~54 GFLOP/token versus ~12 for Flash-Next's active path, so even on a 4090 (13.5 GB at 4-bit) 650M tokens cost days. Teacher compute, not storage, is what limits the KD arm; sparse KD on a subset (the frozen 50M row) is the right shape.
- Nothing here is a quality result, and the 8K student's KD benefit remains unmeasured.
