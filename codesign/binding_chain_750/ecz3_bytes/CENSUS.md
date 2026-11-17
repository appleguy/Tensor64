# G3 PI-byte census

Build: `t64rom1:x5v6g5l2realmoe10f57644cce525f981d42982`
ROM SHA-256: `f2a408f269aa6362f2775768fc87ce4f29b59da7d504b173585d99f057b2bf32`
Input: `/Volumes/NVM/Tensor64-Private/working/b-ecz4/build_fast_round_poll/g5l2` (5 groups, 2 layers/group, expert slots 2)

Counts are source-record DMA bytes from the built core assets: one shared record plus one routed expert per physical layer per generated token. Pass 1 reuses the pass-0 layer/expert and adds no PI payload. Tensor spans include their 64-byte record alignment; CPU norms and step embeddings are itemized separately.

Total: **14,757,760 B/token** in **20** transfers; expected geometry: **14,757,760 B/token**.

## Per-group bytes/token

| Group | Bytes/token |
|---:|---:|
| 0 | 2,951,552 |
| 1 | 2,951,552 |
| 2 | 2,951,552 |
| 3 | 2,951,552 |
| 4 | 2,951,552 |

## Per-tensor bytes/token

| Tensor | Loads/token | Payload B/token | PI span B/token |
|---|---:|---:|---:|
| attn_norm | 10 | 25,600 | 25,600 |
| ffn_norm | 10 | 25,600 | 25,600 |
| moe_wd | 10 | 1,651,200 | 1,651,200 |
| moe_wg | 10 | 1,651,200 | 1,651,200 |
| moe_wu | 10 | 1,651,200 | 1,651,200 |
| step_embed | 10 | 51,200 | 51,200 |
| wd | 10 | 1,857,600 | 1,857,920 |
| wg | 10 | 1,857,600 | 1,857,920 |
| wk | 10 | 412,800 | 412,800 |
| wo | 10 | 1,651,200 | 1,651,200 |
| wq | 10 | 1,651,200 | 1,651,200 |
| wu | 10 | 1,857,600 | 1,857,920 |
| wv | 10 | 412,800 | 412,800 |

## Per-group/layer transfer totals

| Group | Layer | Shared B | Routed expert B | Total PI B/token |
|---:|---:|---:|---:|---:|
| 0 | 0 | 980,416 | 495,360 | 1,475,776 |
| 0 | 1 | 980,416 | 495,360 | 1,475,776 |
| 1 | 0 | 980,416 | 495,360 | 1,475,776 |
| 1 | 1 | 980,416 | 495,360 | 1,475,776 |
| 2 | 0 | 980,416 | 495,360 | 1,475,776 |
| 2 | 1 | 980,416 | 495,360 | 1,475,776 |
| 3 | 0 | 980,416 | 495,360 | 1,475,776 |
| 3 | 1 | 980,416 | 495,360 | 1,475,776 |
| 4 | 0 | 980,416 | 495,360 | 1,475,776 |
| 4 | 1 | 980,416 | 495,360 | 1,475,776 |

## Per-group/layer/tensor bytes/token

Every listed tensor is streamed once per selected layer; expert entries are scaled by top-k.
| Group | Layer | Tensor | Class | Loads/token | Payload B/token | PI span B/token |
|---:|---:|---|---|---:|---:|---:|
| 0 | 0 | wq | shared | 1 | 165,120 | 165,120 |
| 0 | 0 | wk | shared | 1 | 41,280 | 41,280 |
| 0 | 0 | wv | shared | 1 | 41,280 | 41,280 |
| 0 | 0 | wo | shared | 1 | 165,120 | 165,120 |
| 0 | 0 | wg | shared | 1 | 185,760 | 185,792 |
| 0 | 0 | wu | shared | 1 | 185,760 | 185,792 |
| 0 | 0 | wd | shared | 1 | 185,760 | 185,792 |
| 0 | 0 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 0 | 0 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 0 | 0 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 0 | 0 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 0 | 0 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 0 | 0 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 0 | 1 | wq | shared | 1 | 165,120 | 165,120 |
| 0 | 1 | wk | shared | 1 | 41,280 | 41,280 |
| 0 | 1 | wv | shared | 1 | 41,280 | 41,280 |
| 0 | 1 | wo | shared | 1 | 165,120 | 165,120 |
| 0 | 1 | wg | shared | 1 | 185,760 | 185,792 |
| 0 | 1 | wu | shared | 1 | 185,760 | 185,792 |
| 0 | 1 | wd | shared | 1 | 185,760 | 185,792 |
| 0 | 1 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 0 | 1 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 0 | 1 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 0 | 1 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 0 | 1 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 0 | 1 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 1 | 0 | wq | shared | 1 | 165,120 | 165,120 |
| 1 | 0 | wk | shared | 1 | 41,280 | 41,280 |
| 1 | 0 | wv | shared | 1 | 41,280 | 41,280 |
| 1 | 0 | wo | shared | 1 | 165,120 | 165,120 |
| 1 | 0 | wg | shared | 1 | 185,760 | 185,792 |
| 1 | 0 | wu | shared | 1 | 185,760 | 185,792 |
| 1 | 0 | wd | shared | 1 | 185,760 | 185,792 |
| 1 | 0 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 1 | 0 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 1 | 0 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 1 | 0 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 1 | 0 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 1 | 0 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 1 | 1 | wq | shared | 1 | 165,120 | 165,120 |
| 1 | 1 | wk | shared | 1 | 41,280 | 41,280 |
| 1 | 1 | wv | shared | 1 | 41,280 | 41,280 |
| 1 | 1 | wo | shared | 1 | 165,120 | 165,120 |
| 1 | 1 | wg | shared | 1 | 185,760 | 185,792 |
| 1 | 1 | wu | shared | 1 | 185,760 | 185,792 |
| 1 | 1 | wd | shared | 1 | 185,760 | 185,792 |
| 1 | 1 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 1 | 1 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 1 | 1 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 1 | 1 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 1 | 1 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 1 | 1 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 2 | 0 | wq | shared | 1 | 165,120 | 165,120 |
| 2 | 0 | wk | shared | 1 | 41,280 | 41,280 |
| 2 | 0 | wv | shared | 1 | 41,280 | 41,280 |
| 2 | 0 | wo | shared | 1 | 165,120 | 165,120 |
| 2 | 0 | wg | shared | 1 | 185,760 | 185,792 |
| 2 | 0 | wu | shared | 1 | 185,760 | 185,792 |
| 2 | 0 | wd | shared | 1 | 185,760 | 185,792 |
| 2 | 0 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 2 | 0 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 2 | 0 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 2 | 0 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 2 | 0 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 2 | 0 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 2 | 1 | wq | shared | 1 | 165,120 | 165,120 |
| 2 | 1 | wk | shared | 1 | 41,280 | 41,280 |
| 2 | 1 | wv | shared | 1 | 41,280 | 41,280 |
| 2 | 1 | wo | shared | 1 | 165,120 | 165,120 |
| 2 | 1 | wg | shared | 1 | 185,760 | 185,792 |
| 2 | 1 | wu | shared | 1 | 185,760 | 185,792 |
| 2 | 1 | wd | shared | 1 | 185,760 | 185,792 |
| 2 | 1 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 2 | 1 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 2 | 1 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 2 | 1 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 2 | 1 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 2 | 1 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 3 | 0 | wq | shared | 1 | 165,120 | 165,120 |
| 3 | 0 | wk | shared | 1 | 41,280 | 41,280 |
| 3 | 0 | wv | shared | 1 | 41,280 | 41,280 |
| 3 | 0 | wo | shared | 1 | 165,120 | 165,120 |
| 3 | 0 | wg | shared | 1 | 185,760 | 185,792 |
| 3 | 0 | wu | shared | 1 | 185,760 | 185,792 |
| 3 | 0 | wd | shared | 1 | 185,760 | 185,792 |
| 3 | 0 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 3 | 0 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 3 | 0 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 3 | 0 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 3 | 0 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 3 | 0 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 3 | 1 | wq | shared | 1 | 165,120 | 165,120 |
| 3 | 1 | wk | shared | 1 | 41,280 | 41,280 |
| 3 | 1 | wv | shared | 1 | 41,280 | 41,280 |
| 3 | 1 | wo | shared | 1 | 165,120 | 165,120 |
| 3 | 1 | wg | shared | 1 | 185,760 | 185,792 |
| 3 | 1 | wu | shared | 1 | 185,760 | 185,792 |
| 3 | 1 | wd | shared | 1 | 185,760 | 185,792 |
| 3 | 1 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 3 | 1 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 3 | 1 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 3 | 1 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 3 | 1 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 3 | 1 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 4 | 0 | wq | shared | 1 | 165,120 | 165,120 |
| 4 | 0 | wk | shared | 1 | 41,280 | 41,280 |
| 4 | 0 | wv | shared | 1 | 41,280 | 41,280 |
| 4 | 0 | wo | shared | 1 | 165,120 | 165,120 |
| 4 | 0 | wg | shared | 1 | 185,760 | 185,792 |
| 4 | 0 | wu | shared | 1 | 185,760 | 185,792 |
| 4 | 0 | wd | shared | 1 | 185,760 | 185,792 |
| 4 | 0 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 4 | 0 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 4 | 0 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 4 | 0 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 4 | 0 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 4 | 0 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |
| 4 | 1 | wq | shared | 1 | 165,120 | 165,120 |
| 4 | 1 | wk | shared | 1 | 41,280 | 41,280 |
| 4 | 1 | wv | shared | 1 | 41,280 | 41,280 |
| 4 | 1 | wo | shared | 1 | 165,120 | 165,120 |
| 4 | 1 | wg | shared | 1 | 185,760 | 185,792 |
| 4 | 1 | wu | shared | 1 | 185,760 | 185,792 |
| 4 | 1 | wd | shared | 1 | 185,760 | 185,792 |
| 4 | 1 | attn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 4 | 1 | ffn_norm | shared_cpu_tail | 1 | 2,560 | 2,560 |
| 4 | 1 | step_embed | shared_cpu_tail | 1 | 5,120 | 5,120 |
| 4 | 1 | moe_wg | routed_expert | 1 | 165,120 | 165,120 |
| 4 | 1 | moe_wu | routed_expert | 1 | 165,120 | 165,120 |
| 4 | 1 | moe_wd | routed_expert | 1 | 165,120 | 165,120 |

## Accounting limits

- Exact transfer sizes are read from each real packed group's directory; tensor ranges are checked against its manifest layout and shared/expert record sizes.
- Output bytes are the payload transferred for model weights/norm/step tensors, including internal alignment padding; request setup, row-input traffic, PI idle, and cache-line effects are not included.
- Reference strict RDRAM headroom: 7,597,480 - 6,939,952 = 657,528 B.
