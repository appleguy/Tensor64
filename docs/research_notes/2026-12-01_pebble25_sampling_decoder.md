# Pebble-25M: deterministic sampling decoder (repetition penalty + top-k + temperature)

t64-lead, 2026-12-01. **Evidence class: HOST** (real λ=0.01 pack, the guest's own C core built
natively on mac.local). No console run: the console is parked
(`2026-12-01_console_boot_diagnosis.md`).

## Why
Pebble's demo decoded greedily, and its output loops ("I'm glad you're here," she said. ×3). The
retro prior art samples: the SNES chatbot uses a temperature LUT + xorshift
(`2026-12-01_tiny_model_prior_art_486_snes.md`). On the older lineage, decoding control took
coherence from 0/20 to 7/20 (`2026-11-26_n64_upsized_design.md:24-28`).

## What changed
- `pebble_core.{h,c}`: `pb_sampler_init/clear/push` and `pb_sample()`.
  1. CTRL-style repetition penalty (divide a positive logit, multiply a negative one), once per
     distinct token in a window of the last 64 fed tokens (prompt included).
  2. Stable top-k (k ≤ 64) by insertion.
  3. Weights exp(−Δ/T) taken from a 256-entry Q16 table in 1/16-nat steps. The table is built
     by an **integer recurrence** (K = round(e^(−1/16)·2^30)), so there is no libm and every
     platform gets the same table.
  4. A xorshift32 draw.

  Host and guest pick the same token for identical logits (IEEE single ops only, with
  `-ffp-contract=off`, which the ROM build already uses).
- `main.c`: `PEBBLE_SAMPLING` (default **0** = original greedy), `PEBBLE_TOP_K` 40,
  `PEBBLE_TEMP_Q8` 179 (0.70), `PEBBLE_REP_Q8` 333 (1.30), `PEBBLE_REP_WINDOW` 64,
  `PEBBLE_SEED` 0x54363434. New log line `T64BENCH,PEBBLE_DECODE,...` records the settings.
- `Makefile`: fixed `-DPEBELLE_GEN_TOKENS` → `-DPEBBLE_GEN_TOKENS` (`PEBBLE_GEN` was silently
  ignored, masked because both defaults are 20), and added `PEBBLE_SAMPLING ?= 0`.
- Guest cost: one pass over 2,048 logits plus ≤ 64·64 window compares per token. That is
  negligible next to ~25 M MAC/token; not measured on console.

## Checks (mac.local `~/T64-build/pebble-sample-20261201`, pack `15c34196…`)
- **Greedy unchanged:** a build of HEAD's unmodified `main.c`/`pebble_core.*` and the new
  `PEBBLE_SAMPLING=0` build give identical token ids: 5 prompts × 48 tokens (`cmp`:
  identical).
- **Deterministic:** two `PEBBLE_SAMPLING=1` runs give identical token ids.
- **N64 build:** full ROM with the real pack and `PEBBLE_SAMPLING=1` (toolchain
  `/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain`), mac.local
  `~/T64-build/pebble-rom-20261201/benchmarks/n64/pebble25_demo/pebble25_demo.z64`.
  - 18,989,056 B, SHA-256 `ffeb539fe7fc3cb4c6f00f42b1ca8b307b4e15fc59a56868466c5d15ccc6595c`.
  - Embedded pack SHA-256 `15c3419678c3f747fb58b3ccbcbc544617d1d55c30f13df70384f6cb2295cb30`.
  - The ELF calls `pb_sample` at 2 sites and `pb_argmax` directly at none.
  - Superseded for the visit by the GPTQ-pack ROM `0d425a7e…` (`2026-12-01_pebble25_gptq_pack.md`).

## Result (HOST, 5 demo prompts × 48 generated tokens, mean per prompt)

| decoder | distinct-1 | distinct-2 | repeated-trigram share |
|---|---:|---:|---:|
| greedy (current ROM) | 0.533 | 0.621 | **0.343** |
| sampled (k 40, T 0.70, rep 1.30/64) | 0.908 | 0.991 | **0.000** |

Greedy, then sampled (excerpts, the prompt is the first words):
- *She opened the door and saw* — greedy: "the door."I'm glad you're here," she said. "I'm glad you're
  here.""I'm glad you're here," she said…"; sampled: "that she had found a suspicious object.They
  were told they were going through an unknown, but they were not informing them that something
  was missing."
- *My favorite thing about summer is* — greedy: "that I love the sun. I love the sun and the moon.
  I love the sun and the moon. I love the sun and the moon."; sampled: "how you do it. I mean, the
  way that the sun's rays wobble and shine a glowing light on us all…"

Reading: sampling removes the loops completely on this panel. The text is more varied, but still
drifts semantically: it is a 25 M base model, not chat-tuned. Distinct-n only measures
repetition, not coherence. A judged coherence score (backlog: Pebble quality scorecard with blind
judges) is the next measurement, and the settings (k, T, penalty) should be tuned against it,
not against distinct-n.

## Blind judged screen: greedy beats T 0.7 sampling on the owner's question (provisional)
Protocol `2026-11-20_blind_eval_protocol.md`, local rater only: **uncalibrated** until the 16 owner labels
exist, so this is a screen, not a gate.
- Setup: sealed 72-prompt fixture `heldout_ontopic_v1.jsonl`, GPTQ pack `9589ebb2…`, 64 new tokens, host C core.
- Sheet: `blind_pairs.py` seed 64013, sheet `fe64cbbd…`, key kept on mac.local.
- Judge: ds4 at max effort, temp 0, both orders, `judge_blind_pairs.py`. 144 requests, 0 errors.

| | greedy | sampled k40/T0.7/rep1.3 | tie | unstable |
|---|---:|---:|---:|---:|
| all 72 | **51** | 3 | 3 | 15 |

Every category favours greedy (two-sided sign p ≤ 0.022 per category).

Reading: the sampler removes loops, but at T 0.7 it drifts off topic, and staying on topic is the owner's criterion.
Distinct-n was the wrong target. Next arm: greedy + repetition penalty only (`PEBBLE_TEMP_Q8=0`, rep 1.3), judged
against greedy. The visit ROMs currently carry T 0.7 sampling and should follow whichever arm wins.
Raw: mac.local `~/T64-build/pebble-eval-20261201/blind_greedy_vs_sampled/` (judge_raw.jsonl, judge_ratings.txt, key.json).
