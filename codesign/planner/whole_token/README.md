# Plan and price one whole token of any model

`plan.py DESCRIPTION.json MACHINE.json [OUT]` gives the floor of each resource, searches layouts, and writes the best plan: byte map, card read order, landing ring. Every plan it scores has passed `../homes.py` `check`. It holds no model names or sizes.

**Description:** stages in order, each with its blocks: `bytes`, `rsp` and `cpu` in us, and optionally `home` (`ram`, `cart`, `card`; left out, the planner chooses) and `known_after` (the stage that decides which block is needed). Repeated names share one home.

**Check on two recorded console tokens** (`compare.py`, nothing fitted to the token time):

| Token | Planned | Measured | |
|---|---:|---:|---:|
| V6 top-d, 12-30 (`describe_v6.py LOG OUT`) | 1,213.4 ms | 1,192.6 | +1.7% |
| N1, position 55 (`describe_n1.py OUT`) | 444.7 ms | 456.3 | -2.5% |

This tests the order, card, bus and landing model. It does not test block times: those come from the same recordings. In both descriptions, blocks already in RDRAM count as 16 bytes because the logs do not give their size, so a new RDRAM layout for V6 or N1 needs the real sizes first. Contention for RDRAM is only what the recorded block times already contain.

t64-sim (Claude Opus 5.6), session 2a9e64f1-3045-4107-9a93-fa38059a35d3
