# Review of the three 25M Web results, and next priority

Written by tensor64-lead. Every number below is a tool output, quoted.

## Verdict on the three results

| result | verdict | why |
|---|---|---|
| RSP scalar W6 decoder (`t64-pebble25-rsp-w6-20261121`) | **accepted, with a narrower conclusion than it states** | 496 instr/group is right; scalar route is dead. But "cannot meet 1 tok/s" is too weak — see below. |
| Per-group W4/W8 mix (`t64-pebble25-groupmix-20261121`) | **accepted, line closed** | 0.050218 KL vs 0.008883 uniform W6 at equal bytes, 5.65x worse. Second independent negative on mixed precision. |
| FP16 output-bias fix (`t64-pebble25-biasfix-20261121`) | **accepted, adopt at W8 only** | 0.008883→0.008848 (0.4%) at W6, 0.000588→0.000572 (2.8%) at W8, for 65,764 B. Priced at 51.37 ms/MB that is 3.38 ms/token = 0.348% of token time: break-even at W6, clear win at W8. |

I re-derived the scalar cost from `W6_SCALAR_COST_RECEIPT.json`: 377,460 groups x 496 = 187,220,160 instructions, / 62.5 MHz = 2.995523 s/token. Correct. (That group count is the nonresident PI count; decode actually covers 395,700 groups, so the scalar route is 3.14 s/token. Either way it is ~3x over budget - see the correction below.)

## The framing correction that reorders the work

The W6 weight stream alone is 18,882,464 B / 19,467,979 B/s = **0.969924 s/token = 1.031 tok/s with a zero-cost decoder and zero compute**. Headroom to a 1 tok/s target is 30.1 ms, 3.10% of the stream.

So the target is bandwidth-bound before it is decode-bound: no decoder, however free, has margin at W6 under the inherited prior. The scalar result proves the current decoder is ~3x over budget, not that the codec is wrong.

## The instruction budget the next decoder must hit

> **Correction 2026-11-24 (tensor64-lead, after the b-ibrc1 audit).** Two group counts are in
> play here and the table conflates them.
> *For PI bytes* the W6 stream is `pi_B = 18,882,464` = 18,993,600 code bytes − 875,520 pinned
> (`blocks.7.wqkv`) + 622,592 KV128 + 141,312 conv + 480 embed row, i.e. 0.969924 s at
> 19,467,979 B/s = 60,620,250 cycles, and the **nonresident** group count is 377,460.
> *For decode work* the count is **395,700** groups (25,324,800 codes / 64): the pinned matrix is
> resident as six-bit codes, since its fp16 form is 2,334,720 B against an 883,328 B pin cap, so
> it is still decoded inline every token and residency saves PI traffic only.
> Consequences: the PI break-even budget is `60,620,250 / 395,700 = **153.20 instr/group**`, not
> the 160.6 below (that is the wall divided by 377,460, which silently drops the pinned matrix's
> decode cost). The design target of 128 instr/group = 0.8104 s = **83.55 %** of the wall, which
> is the figure `turn08-prompt.txt` already used, so this table's 160.6 row is the odd one out.
> At 2.0547 instr/code (131.5 instr/group) the decoder costs 0.8325 s/token = 85.84 % of the wall,
> leaving **14.16 %**; body-only 116.5 instr/group leaves 23.95 %. The scalar 496 figure is
> likewise 3.14 s/token over 395,700 groups (3.00 s over the nonresident count). The conclusions
> below do not change: the decoder must be near 2.0 instr/code, and W6's few-percent headroom at
> 1 tok/s is why the codec alone cannot reach it.

> **Correction 2026-11-24 (b), found by n64-console while auditing b-vm8u5.** The table below had
> the same divisor defect one row further down than the note above fixed: it subtracted the matvec
> and DMA charges and then divided the remainder by 377,460. Those charges are fixed costs that
> leave *decode* work for all 395,700 groups, so the remainder has to be divided by 395,700.
> Correct chain: `60,620,250 / 395,700 = 153.20`, `(60,620,250 − 3,165,600) / 395,700 = 145.20`,
> `(60,620,250 − 3,165,600 − 2,000,000) / 395,700 = **140.14** instr/group`. The old 152.2 and
> 146.9 rows were both inflated by the missing pinned matrix's share. Consequence for the
> b-ibrc1 audit: the 131.5 instr/group full call is **8.64** under the budget, not 15.4 under, and
> body-only 116.5 is 23.64 under. Verdict unchanged — still under budget, still only 6.2 % of
> slack in the full call — but the margin is half what this document said.
> Re-derived here from the same three inputs; the wall, matvec and DMA figures are unchanged.

| quantity | value |
|---|---|
| RSP cycles available inside the PI wall at 62.5 MHz | 60,620,250 /token |
| minus 8-wide int8 matvec over all 25,324,800 codes (395,700 groups) | 3,165,600 |
| per-group decode budget, all 395,700 groups | 153.20 instr/group |
| after the matvec charge | 145.20 instr/group |
| after the matvec charge + 2M cycles DMA over the 377,460 nonresident groups | **140.14 instr/group** |
| **design target (2.0 instr/code)** | **128 instr/group** (92.07 % of the wall with both charges) |
| current full per-call stream (2.0547 instr/code) | 131.5 instr/group, **8.64 under** (94.36 % of the wall) |
| current body-only stream | 116.5 instr/group, 23.64 under (84.57 % of the wall) |
| current scalar cost | 496 instr/group (3.54x the 140.14 budget) |

The separate "share of the wall" percentages used elsewhere in this document (85.84 / 83.55 /
76.05 %) are decode issue divided by the whole wall and are unaffected: they already charge the
full 60,620,250 cycles.

## Why the fix is fidelity-free

The 48-byte group layout is ours; the checkpoint is not. A permutation of the same 64 signed six-bit values has **identical numeric content and identical KL**. So the bit layout is a free variable, and the right one is whatever the RSP's vector ops can dismantle with fixed shifts — no per-lane variable shift, no byte permute (the RSP has neither).

Candidate worth costing: low 4 bits as packed nibbles (32 B) + a 2-bit high plane (16 B) = 48 B, same size. Decode = fixed shift + mask per byte lane, one high-plane fetch, shift-4, OR, one explicit sign-extend step for two's-complement six-bit.

## Where W6 sits against 1 tok/s

| bits | code bytes/token | zero-resident stream | tok/s |
|---|---:|---:|---:|
| W4 | 12,662,400 | 0.650422 s | 1.537 |
| W5 | 15,828,000 | 0.813027 s | 1.230 |
| W6 | 18,993,600 | 0.975633 s | 1.025 |
| W8 | 25,324,800 | 1.300844 s | 0.769 |

Bytes available for exactly 1.000 tok/s: 19.468 MB at 0% compute overhead, 17.521 MB at 10%, **15.574 MB at 20%**, 13.628 MB at 30%.

W5 lands at 15.828 MB, i.e. just over the 20%-overhead budget and inside an 18.70% one. **Nobody has produced a W5 GPTQ point for 25M** — the curve has W4, W6, W8 only. It is the cheapest missing measurement in the whole program: same harness, one bit-width argument.

Its floor is now priced in `PEBBLE25_PI_FRONTIER.json` (`bit_width_streams`, `recorded: false`): W5 base
0.810208 s/token (1.234 tok/s), W5 with all three resident terms slimmed 0.671911 s/token (1.488 tok/s),
-30.73% vs the W6 base. Compute headroom at exactly 1 tok/s is 34.96% / **18.70%** / 2.44% / -30.08% for
W4 / W5 / W6 / W8. So W5 is the only format near the target that leaves room for a real decoder and
matvec; W6 leaves 2.44%, which is why its decoder work cannot by itself reach 1 tok/s.

Note the pin becomes **`wte` alone** at W5 (819,200 B fits the 883,328 B cap); at W6 `wte` is too big for
the cap and the knapsack picks a 875,520 B mix. Different pinned matrices per width, same knapsack.

## Recommended priority, in order

1. **Fidelity-free layout re-pack onto the vector GEMV we already ship.** The scalar loop is 7.75 instr/code; the shipping 10M INT4 fused kernel's `unpack_4words` is 20 instructions per 128 weights = 0.15625 instr/weight, a 49.6x gap. Extending that tile (4-bit tile + a 2-bit plane = 48 B/group) is the route under budget, and I verified the split is byte-identical on all 21 tensors of the real W6 archive. Turn 08 prompt staged at `turn08-prompt.txt`.
2. **W5 GPTQ point.** Fills the format curve at the exact byte budget a 1 tok/s target leaves. Cheap; decides whether fidelity work should target W5 or W6.
3. **QAT — last, and only after acceptance is defined.** QAT improves a KL number that nobody has decided is failing: best 25M candidate is W8 GPTQ 5.88e-4, which is 588x over a 1e-6 gate that the 10M model itself failed. QAT's payoff is invisible until there is a task panel. My recommendation is not to spend the next turn there.
4. **Architecture change (in_proj + out_proj = 58.5% of codes).** The only >2x lever, but it is a retraining program, not a turn.

## Corrections to the Web lane's own recommendation

It recommends "quality-aware retraining of a compression-friendly checkpoint, while designing a fused/vector RSP decoder". I agree with the second half, disagree with the ordering: the decoder layout is fidelity-free and takes one turn, the retrain is open-ended and needs an acceptance criterion that does not exist. Do the free thing first.

## Send status

Turn 08 prompt is written and `prepare` was attempted against thread `6b0127e9`. Refused: composer `locked` on `"Usage limit reached"`, `picker: locked`, and `pro-quota status` reports `state: exhausted`, `blocker: ui-locked`, `locked_since 2026-11-18`, `next_reset_earliest 2026-11-25`. So GPT-6/Pro Web turns are unavailable until at least 2026-11-25 on this account, in addition to the `b-uioy9` settle cap. Nothing was sent; no state was mutated.
