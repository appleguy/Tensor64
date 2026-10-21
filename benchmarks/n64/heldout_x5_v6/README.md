# X5 v6 synthetic MoE expert-streaming variant

Select `X5V6_MOE_E=0|8|14` with `scripts/build_heldout_x5_v6.py --moe-e E --builds g3l2`. **E=0 keeps the original dense 1344-wide model and golden expected.json**. E=8 and E=14 use a shared 672-wide FFN plus a top-1 routed 672-wide expert for each of six physical layers. The Engram stand-in is unchanged. These are seeded synthetic model weights and deterministic routing, **not trained MoE quality**; ROM build/host oracle results are not physical performance evidence.

## Cartridge / PI layout

Each `x5v6_core_g.bin` has magic `T64MOE01`, two physical-layer entries in a 64-byte header, and an entry `(shared_off, shared_bytes, expert_off, expert_bytes)` for each layer. Each layer stores **one aligned shared attention + shared FFN record, followed by E aligned, fixed-stride FFN expert records**. Every record contains WG, WU and WD codes/scales; all offsets and strides are 64-byte aligned. The WD matrix is **512 × 672**, encoded as ten complete 64-column tile groups and one *compact 32-column* group. It is **not** serialized as 512 × 704. See `scripts/x5v6_moe.py:27` (tile truncation), `scripts/x5v6_moe.py:98` (group header) and `scripts/x5v6_moe.py:125` (extent/alignment validation); `x5v6_main.c:232` validates the same directory on the guest.

The existing **three-slot** PI ring is preserved. Logical load `k = token * 2G + group * 2 + layer` owns slot `k % 3` until the layer's **last loop** finishes. With MoE, one logical load issues two consecutive PI reads into the *same* slot: shared record into its beginning, then only the selected expert into `slot + shared_bytes`. No extra ring slot, no full expert bank in RDRAM. The chain does not finalize or free the slot between the two reads. See `x5v6_chain.h:64` (two-phase completion), `x5v6_main.c:449` (shared DMA), `x5v6_main.c:497` (expert DMA), `x5v6_main.c:334` (matrix mapping). Test `test_moe_chain.c` exercises deferred second DMA and single-in-flight invariants.

At G3R2, the receipts estimate **8,272,896 PI bytes/token** for both E=8 and E=14, versus **8,272,128** for dense F1344, a difference of **768 B/token** due to alignment. Each logical load has two hardware DMA operations; 6 loads/token means 12 PI DMA operations/token.

## Routing / oracle

The row backlog's `route_mode=per_layer` ties a physical layer's selected expert **across both loops**; it is not per-step routing. `prev_token_early` computes routes for token `t` from token `t-1`'s state **after the first shared pass** (group 0, loop 0, layer 0, before that layer's routed expert). Position zero selects expert 0. The deterministic hash router is `x5v6_moe.h:20`. The staged decoder core publishes next-token routes at `scripts/x5v6_moe_core_patch.py:38`, and guest `x5v6_main.c:856` places them in a route table for PI issue. Routing never depends on token `t`'s compute, so there are **no lookahead mispredictions**. The host oracle uses the *same C route header* and E-specific expert bank; `host_oracle.c` computes the four timed token IDs and FP32-logits CRC32s. A separate Python reference checks the hash routing contract.

The RSP uses ten full INT4 WD tiles, and CPU adds the final compact 32-column Q15 tile with matching signed floor semantics (`x5v6_main.c:169`; `benchmarks/n64/kernels/gemv_i4.c`). `test_moe_tail.c` compares every 672-column output to an independently 704-column zero-padded reference.

## Verification boundary

Builder outputs provide ROM/ELF SHA-256, expected.json, manifest.json, staged source/host oracle, ROM asset offsets, SDRAM image size (limit 64 MiB) and conservative RDRAM estimate (strict 7,597,480 B; stretch 8,357,228 B). Host invariants and native MIPS compilation are **offline only**. The separate codesign HIL owner must freeze predictions and acquire console lock before any physical validation. Do not treat the simulator's ~582–584 ms/token as a measured result.
