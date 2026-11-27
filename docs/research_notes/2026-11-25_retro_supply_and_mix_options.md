# Retro / N64 supply and corrected continued-pretraining mix options (gc-xfio, canonical b-913l.8.2)

Status: read-only measurement. No corpus was modified, no GPU used. Measured 2026-11-27; the file name carries the assignment date. Base checkpoint: 81bf07a6 (g2b seed-1996 main final.pt, step 21900, 2.87B tokens seen, 16,384-vocab frozen tokenizer, sha256 21e89114...). Supersedes the raw (pre-dedup) estimates in experiments/g2b_sft_design/retro_mix/RESULT.md and the stale restatement on branch sabi/xhigh-trial-20261126 (8e5569d80).

## 1. Method

- Tokens are counted with the frozen g2b-prod-frozen tokenizer (16,384 vocab). The 8k d640 tokenizer does not apply.
- Corpora are on WRX80 at /srv/wNVM/datasets/tensor64/b-913l8-refresh (admitted/*, retro_admitted.jsonl, cross_dedup/) and corpus-build-20261117/retro/retro_text.schema5_docidfix.parquet. Admission pipeline (retro_run/admit.go): English filter, exact dedup, near dedup, common-word cut, decontam against 1,394 eval key units (fixed95, loop95, blind128, panel391, heldout200).
- "N64 path" is the admission n64 flag (path/URL based). "N64 text mention" is a text match for `nintendo 64 | ultra 64 | n64` (key `"n64":` excluded). "Substantive" means 3 or more mentions in the doc.
- Scratch and scripts: /Volumes/NVM/AI_Agent_Runtime/tmp/gc-xfio/ (measure_retro.py/json, web_grep.sh, web_tok.py, mix_calc.py).

## 2. Supply per candidate source

| Source | Docs | Tokens | Dedup status | Licence / rights |
|---|---|---|---|---|
| GameFAQs, n64 path = false | 33,074 | 121.23M | exact + near dedup, decontam applied | private research only; no blanket licence; no release |
| GameFAQs, n64 path = true | 1,714 | 5.95M | same | same |
| Internet Archive, n64 false / true | 132 / 27 | 0.60M / 0.12M | same | per-item, rights not reviewed here |
| **retro_admitted total** | **34,947** | **127.90M** | 166,593 in, 164,712 English, 46,525 exact, 46,114 near, 9,222 common-word cut, 11,167 decontam-dropped (11,157 key-anchor) | see above |
| of which N64 path (GF + IA) | 1,741 | 6.07M | | |
| of which N64 text mention | 740 | 2.84M | | |
| ArcadeRTFM machines DB (retro_text.parquet) | 4,320 | 6.00M | not in the admission run; no dup scan done | CC0-1.0 (database), arcade hardware, not N64 |
| Pan Docs (retro_text.parquet) | 75 | 0.097M | same | CC0-1.0, Game Boy docs |
| Fact bank retro v1 (convention_curriculum_v1/fact_bank_retro_v1) | 324 families, 972 cards | about 0.016M | curated, decontam-clean by construction | CC-BY-4.0 Copetti paraphrase and MIT |
| Web admitted: dclm_edu | 3,698,843 | n/a (full file not tokenized) | cross dedup vs P2 dropped 61,933 docs in the mix build | upstream dataset card (not re-verified) |
| Web admitted: fineweb_edu_dedup | 4,007,337 | n/a | 254 P2 dups dropped in the mix build | same |
| Web admitted: cosmopedia_v2 | 1,842,253 | n/a | 0 dropped | synthetic, upstream card |
| Web, N64 text-mention docs: dclm / fineweb / cosmopedia | 3,903 / 2,418 / 40 | 39.51M / 26.80M / 0.04M | | |
| Web, substantive (3 or more mentions) | 103 / 14 / 11 | 0.408M / 0.115M / 0.013M (0.54M total) | | |
| Web, 10 or more mentions | 13 / 3 / 4 | 0.045M / 0.012M / 0.005M | | |
| Web admitted, path n64 flag true | 2,125 / 1,542 / 314 | not tokenized | | |
| Web retro-proxy keyword docs (video game, Nintendo, Sega, arcade...) | 53,038 / 32,622 / 65,095 | not tokenized | keyword proxy only; overstates retro | |

Reading the web rows: the N64-mention docs are long pages with passing mentions (about 10k tokens each in dclm, 11k in fineweb). Only about 130 docs are really about N64. The earlier estimate of about 560M unique retro tokens and 21.3M N64 tokens was pre-dedup; measured unique retro is 127.9M and N64 path 6.07M. The mix_manifest subsets used in the earlier run (retro 127,965,095 tok; cosmopedia 220.8M; fineweb 431.1M; dclm 481.4M; P2 852.3M) are the reusable pools for the web and replay slots.

## 3. Comparison to curriculum_v1 and fixed95

- curriculum_v1 topic_bp retro_games_hardware = 3,500 bp of a 5M-position SFT curriculum = 1.75M target positions (format split prose 1600 bp = 800k, grounded_dialogue 1600 bp = 800k, persona_dialogue 300 bp = 150k positions; credited 355 on 2026-11-01, deficit 1,749,645). It is a supervised-position target, not a pretraining token share. Earlier notes that used 35% as a pretraining share conflated the two.
- Supply against that target: 127.9M admitted retro tokens is about 73x the 1.75M positions, so raw volume is not the constraint. The binding constraint is exact-N64 content: 6.07M tokens path-flagged, 2.84M with text mentions, 0.54M substantive web, 0.016M curated facts.
- P2 (what 81bf07a6 trained on): 851.8M unique tokens, 0.8% retro (about 6.8M tokens), 100% dclm_edu0 web text.
- fixed95 has 95 equal-weight prompts (G2B 20, DGN 20, RSV 20, SEL 20, EOS 15) and no per-topic weights. By keyword, 28 of 95 prompts (29%) touch N64/console content (G2B 8, DGN 2, RSV 8, SEL 7, EOS 3) and 15 of 95 (16%) need a hardware spec fact (cartridge, RDRAM, VR4300, paks, 93.75 MHz, SGI). So the scorecard weight on N64 facts is roughly 16 to 29%, and G2B and RSV are the panels most exposed.

## 4. Exact-N64-fact gap

Document counts containing the fact string (measured; text match, case-insensitive):

| Fact class | P2 (know_cover) | GameFAQs admitted (all / N64 docs) | Web N64-mention docs (dclm/fineweb/cosmo) | Other |
|---|---|---|---|---|
| RDRAM / Rambus | 12 | 2 / 2 | 7 / 3 / 0 | |
| VR4300 | 0 | 0 / 0 | 0 / 3 / 0 | ArcadeRTFM 12 arcade records list a VR4300 CPU (not N64 console facts) |
| Transfer Pak | 0 | 2 / 1 | 0 / 0 / 0 | Pan Docs 1 (Game Boy side) |
| Controller Pak / Memory Pak | n/m | 22 / 12 | 1 / 0 / 0 | |
| Expansion Pak | n/m | 5 / 4 | 7 / 2 / 0 | |
| Rumble Pak | n/m | 8 / 4 | 4 / 6 / 0 | |
| 93.75 (MHz) | n/m | 5 / n/m | n/m | ArcadeRTFM 5 |
| SGI / Silicon Graphics | n/m | 3 / n/m | 11 / 3 / 0 | ArcadeRTFM 5 |
| RCP / RSP / RDP | n/m | n/m | 1 / 0 / 0 | ArcadeRTFM 5 |

Cause: decontam against the eval key units dropped 11,157 key-anchor passages, which includes exactly the spec-fact passages the eval asks for. The admitted corpus is therefore a safe source of N64 flavour (vocabulary, game and accessory prose), not of the RDRAM / VR4300 / Transfer Pak answer facts. Pretraining coverage of those facts is about 0 to 12 docs per fact in P2 and 0 to 3 more in all admitted sources. The only dense exact-fact source is the curated fact bank (324 families, 972 cards, about 16k tokens), and it needs paraphrase expansion if it is to be repeated more than about 20 to 40 epochs. Adding the retro mix will not by itself close this gap; know_cover/RESULT.md found coverage did not predict per-item NLL either (Spearman +0.15), so treat the facts gap as a hypothesis to test with the control arm, not as proven.

## 5. Corrected-mix options (continued pretraining from 81bf07a6)

Assumptions:
- Geometry 131,072 tok/update (16 x 32 x 256), so 300M tokens = 2,289 steps and 600M = 4,578 steps. Reset optimizer, INT4 QAT as in the earlier retro run, same arch e86cfa93, frozen 16k tokenizer.
- Throughput. 4090: 67,386 tok/s (g2b perf-screen k-f200 canary, 200 steps, 26.2M tokens; no steady-state 4090 retro run exists, treat as optimistic). 3090: 37,000 tok/s steady, measured in the earlier retro run (run_retro.log, steps 1700 to 1900: 36.9k to 37.3k, median 36.4k including checkpoint stalls; step 200 was 29.2k). The earlier summary figure of 45.5k tok/s for the 3090 is not supported by the log and is not used.
- Hours = tokens / throughput, plus 0.3 h allowance for evals and final checkpoint (assumption, not measured). Each 11.2 GB checkpoint save costs about 100 s and is already inside the 3090 tok/s figure.
- Epoch cap: 4 epochs on any admitted retro or N64 pool; fact bank up to about 37 epochs only with paraphrase variants.
- GPU jobs need the 4090 lease; at measurement time WRX80 GPUs were busy with inference (vLLM on both 4090s, llama.cpp on the 3090), so a lease or drain must be granted first.

### Option A: conservative, 300M tokens (low forgetting, 20% retro family)

| Slot | Weight | Tokens | Epochs over pool |
|---|---|---|---|
| P2 replay | 60.0% | 180.0M | 0.21 |
| General web replay (dclm/fineweb/cosmopedia, P2-dedup) | 20.0% | 60.0M | 0.05 |
| GameFAQs + IA, non-N64 | 10.5% | 31.5M | 0.26 |
| GameFAQs + IA, N64 path | 6.0% | 18.0M | 2.97 |
| ArcadeRTFM | 3.0% | 9.0M | 1.50 |
| Web N64 substantive docs | 0.4% | 1.2M | 2.2 |
| Fact bank (paraphrase-expanded) | 0.1% | 0.3M | 18.8 |

Cost: 2,289 steps; 4090 1.24 h train (1.54 h with eval); 3090 2.25 h (2.55 h with eval).

### Option B: N64-emphasis, 600M tokens (about 32% retro family)

| Slot | Weight | Tokens | Epochs over pool |
|---|---|---|---|
| P2 replay | 40.0% | 240.0M | 0.28 |
| General web replay | 27.55% | 165.3M | 0.15 |
| GameFAQs + IA, non-N64 | 24.0% | 144.0M | 1.18 |
| GameFAQs + IA, N64 path | 4.0% | 24.0M | 3.95 (at the 4-epoch cap) |
| ArcadeRTFM | 4.0% | 24.0M | 4.0 (at the cap) |
| Web N64 substantive docs | 0.35% | 2.1M | 3.9 (at the cap) |
| Fact bank (paraphrase-expanded) | 0.1% | 0.6M | 37.5 |

Cost: 4,578 steps; 4090 2.47 h train (2.77 h with eval); 3090 4.50 h (4.80 h with eval). The N64-path pool caps at 4% of 600M, so raising the N64 share further needs more distinct N64 text, not more epochs.

### Control arm C: 300M, no retro (attribution)

P2 replay 70% (210M), general web replay 30% (90M). Same steps and cost as A (4090 1.24 h, 3090 2.25 h). Required to separate "more tokens" from "retro tokens"; the earlier plan also called for a control.

### Eval gates (carried over)

fixed95 (equal weight, report per panel), panel391 general-knowledge regression, loop95 and heldout200, plus the 15 hardware-spec items reported separately. Decontam keeps eval key units out of every slot, so any lift on the 15 spec items must come from fact-bank paraphrases and N64 prose, which is the cleaner test.

### Queue prerequisites

1. 4090 lease (or 3090 slot) from the GPU owner; confirm which of the two GPUs the earlier run used (3090) before assuming the 4090 rate.
2. Build the mix (seed 1996, mix_manifest schema) with the weights above; pools above are the existing b-913l8-refresh admitted files plus retro_text.parquet. ArcadeRTFM and Pan Docs were never run through admit.go; run English, dedup and decontam on them first.
3. Paraphrase-expand the fact bank (324 families); that step is not done.
4. Owner rule for the d640 line excludes technical/hex/code/math content; that line is separate and not covered here.
5. Rights: GameFAQs is private-research-only. Any checkpoint trained on it must not be released; this holds for both options.

## 6. Not measured

- A steady-state 4090 tok/s for the real mix (67.4k is a 200-step canary on a different config); the 0.3 h eval allowance.
- Token totals for the full web admitted files and the retro-proxy keyword docs (doc counts only); retro-proxy overstates true retro content.
- Dedup of ArcadeRTFM and Pan Docs against P2 and retro_admitted; exact licence per IA item and per web dataset (taken from upstream cards).
- Whether run_retro.sh's earlier run produced a usable final checkpoint (log read to step 1908 only; final.pt for the base on WRX80 was not located at /srv/wrx-windows/E/Tensor64/g2b-runs-compiled).
- Any effect on fixed95 score; all mix choices are plans, not results.
