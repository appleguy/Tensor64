# Tiny-model prior art for Tensor64: Tiny 2.1 (486/DOS) and "ChatGPT for SNES" (Super FX 2)

t64-lead, 2026-12-01. Owner ask: "study in depth the much smaller model I linked … a Tom's
Hardware PDF / article about a small language model running on a 486", and pursue the overall
Tensor64 vision. This note adds the second retro-console data point that article links to, and
turns both into Tensor64 levers. Nothing here is an N64 measurement.

## Sources
- Tom's Hardware, Mark Tyson, 2026-11-22, owner-supplied PDF, SHA-256
  `35671d47b5407ca37bbfc5266022f8461e9a3dfd40257cb26365c53aef69d6a6` (read in full 2026-12-01).
  It adds nothing technical beyond the repo README. One detail: the repo says it was "Written by
  Fable 5.2 and trained by Opus 5.5". The UI speaks through the PC speaker.
- Tiny 2.1 deep study (exact shapes, cost, capability, failure modes):
  `2026-11-26_tiny21_design_study.md`. N64 sizing: `2026-11-26_n64_upsized_design.md`
  (TN-1M/3M/4M, none built).
- "ChatGPT for SNES" by Benj Edwards, v0.7 (2026-11-02). Primary source: the project page
  https://www.bxfoundry.com/chatgpt_snes/ . Secondary: Anton Retro's teardown of the v0.7 "pure" ROM
  (https://www.antonretro.com/news/chatgpt-for-snes-how-it-works/, 2026-11-23), Neoteo, XDA, and
  Tom's Hardware (2026-11-21). No source repo or model licence is published; the ROM is a download.
  The numbers below are quoted from those sources and were **not** verified against the ROM.

## Side by side

| | Tiny 2.1 (486DX, DOS) | ChatGPT for SNES (Super FX 2) | Tensor64 Pebble-25M (N64) |
|---|---|---|---|
| params | 366,528 | ~2.2 M | ~25 M |
| shape | 4 L × D96, 4 heads, FFN 256, ReLU | 7 L × D128; 4 query heads of 32 sharing **one K and one V head** (GQA); FFN 128→448→128 ReLU, **zero-skipping sparse kernel** | SSM + attention hybrid (see pack reports) |
| tokens | 97 ASCII letters | **8,157 whole words** (hashed lookup) + special/name tokens | 2,048 BPE |
| output head | tied 97-way | **two-stage: 1 of 128 clusters, then 1 of 64 words** ("~40× less work") | 2,048-way GEMV |
| weights | int8, one fp32 scale per row; 381,808 B | int8 + scale tables; word table 4-bit | mixed 4/5/6-bit g64, 18.36 MB |
| compute | scalar **float** matvec on the 486 FPU | all model math on the 21 MHz GSU-2; the 65816 does keyboard and screen | VR4300 + RSP vector unit (int4 GEMV) |
| sampling | greedy | **temperature LUT + 16-bit xorshift** | greedy only (`pebble25_demo/main.c`) |
| knowledge | ~3,500 facts × many wordings, answer-masked QA | conversations written by **gpt-oss-120b**; optional **fact book**: opening sentences of 150,000 Simple English Wikipedia articles on MSU-1 storage, consulted when the model decides to "look something up" | general pretraining (base model) |
| speed | "an answer takes a few seconds" (README) | "each word takes some time to appear" (no figure published) | 0.639 s/token RSP SIM-PIPE; 0.761 s/token budget; **no physical number** |
| quality | template-bound; 0/5 out-of-corpus | "a cat is a small animal. it can be a small hand."; "not a useful assistant" | coherent-but-repetitive host output (greedy) |

Arithmetic check on the SNES size (ours, unconfirmed): word table 8,157 × 128 ≈ 1.04 M values ≈
0.52 MB at 4-bit; 7 layers ≈ 1.09 M int8 ≈ 1.09 MB. So ~1.6 MB plus scales and code fits the 2 MB
LoROM only if the output head is tied to the word table. The "4 MB" in coverage is the browser
download, not the cart.

## What carries to Tensor64

Ranked by expected coherence per N64 cycle:

1. **Sampling instead of greedy (cheap, immediate).** Both retro models are tiny, and the SNES one
   still reads as conversational partly because it samples (temperature LUT + xorshift). Pebble's
   demo is greedy-only, and its output is "coherent-but-repetitive". Repetition control plus
   temperature/top-k in the C core, bit-exact host vs guest, is the first lever. On the older
   lineage this took coherence from 0/20 to 7/20 at no console cost (`2026-11-26_n64_upsized_design.md:24-28`).
2. **Retrieval from cart storage (the SNES "fact book").** The N64 has more room for this than the
   SNES: SC64 has 64 MiB SDRAM and an SD card (measured 0.889 ms per 512 B). A tiny model that
   "looks up" a fact sentence and copies it turns confident nonsense into grounded text. Tensor64 has
   retrieval and engram prior art (`2026-10-10_engram_retrieval_slm.md`) but no on-console fact
   book. Proposed: a TN-1M/3M variant with a lookup token and a word-hash index on SDRAM.
3. **Factorised output head.** A cluster-then-word head cuts the head GEMV ~40× at an 8K vocab. At
   Pebble's 2,048 vocab the head is a small share, so this matters mainly if Tensor64 moves to a
   larger word-level vocab (`chatgpt_night_20261024/night05_factorised_head_plan.md` has the plan).
4. **One shared K/V head (MQA/GQA)** and **ReLU zero-skipping** cut KV bytes and FFN work. Both
   have prior art in the repo (74 and 4 notes). Re-price them for the TN sizes with the RSP kernel
   rates, not the CPU rates.
5. **Teacher-written conversational data** (gpt-oss-120b). This is how a 2.2 M model got a chat
   register. Tensor64's base Pebble has none. It ties to the open SFT decision (backlog item 9).
6. **Whole-word vocabulary** buys context per position, but every new word costs embedding bytes,
   and unknown words fail. Pebble's 2,048 BPE is the safer default; revisit only with a factorised
   head and retrieval.

## Where Tensor64 stands against these

- Tiny runs 0.38 MMAC/token; the SNES model ~2.2 MMAC/token (estimate). The N64 CPU alone measured
  1.7–4.3 MMAC/s, and the RSP int4 GEMV 120.7–129.4 MMAC/s. A TN-1M/3M model on the RSP would beat
  both retro projects by an order of magnitude in tok/s (ANALYTIC). Pebble-25M is the
  "real model" bet at ~1.3 tok/s.
- Neither retro project publishes a measured tokens/s. Tensor64's evidence discipline
  (physical vs SIM vs host) is stricter than either, and it still lacks its own first physical
  token: the console is parked (`2026-12-01_console_boot_diagnosis.md`).

## Proposed next steps (lead backlog)
1. Pebble C core: temperature + top-k + repetition penalty with a deterministic xorshift, bit-exact
   host vs guest; tune on the selection panel (Studio).
2. Price a TN-3M + fact-book variant: SDRAM index bytes, lookup latency at the measured SD/PI rates,
   training data (Simple English Wikipedia openings, licence CC BY-SA, same as SNES).
3. Re-price GQA/MQA + ReLU zero-skip for the TN sizes on RSP rates.
