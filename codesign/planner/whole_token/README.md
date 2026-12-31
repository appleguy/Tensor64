# Plan and price one whole token of any model

`plan.py DESCRIPTION.json MACHINE.json [OUT]` gives the floor of each resource, searches layouts, and writes the best plan: byte map, card read order, landing ring. Every plan it scores has passed `../homes.py` `check`. It holds no model names or sizes.

**Description:** stages in order, each with its blocks: `bytes`, `rsp` and `cpu` in us, and optionally `home` (`ram`, `cart`, `card`; left out, the planner chooses) and `known_after` (the stage that decides which block is needed). Repeated names share one home.

**Check on two recorded console tokens** (`compare.py`, nothing fitted to the token time):

| Token | Planned | Measured | |
|---|---:|---:|---:|
| V6 top-d, 12-30 (`describe_v6.py LOG OUT`) | 1,227.0 ms | 1,192.6 | +2.9% |
| N1, position 55 (`describe_n1.py OUT`) | 444.7 ms | 456.3 | -2.5% |

This tests the order, card, bus and landing model. It does not test block times: those come from the same recordings. Both descriptions carry the true sizes of the blocks the builds keep in RDRAM. The V6 plan uses 6 card pages of 4 blocks; the build also has separate pages for its down blocks (about 28 blocks held at most in the log). Contention for RDRAM is only what the recorded block times already contain.

**Letting it place a whole model.** Give the description a `pool`: every block of the model with `name`, `bytes` and `uses` (mean reads a token). A stage block names its entry in `pool`; `joins: false` marks a block that cannot share a card read with the one before. Homes then come from sizes and use rates only, never from the token being scored.

t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3
