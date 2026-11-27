# Upsized Tiny for the N64: budgets, three sizes, training and console plan (gc-2czn.3)

Seat `tensor64-lead`, 2026-11-26. Bead `gc-2czn.3`, epic `gc-2czn`. Companion study:
`2026-11-26_tiny21_design_study.md` (`gc-2czn.1`).

Labels used throughout: **MEASURED-PHYS** = measured on the physical N64 + SummerCart64;
**MEASURED-HOST** = measured on a host CPU/GPU; **ANALYTIC** = arithmetic over a measured rate and
exact shapes; **PROJECTION** = a quality guess, explicitly not measured. No new console run exists
for any geometry proposed here.

## 0. What is already on the console, and what is not

| item | status |
|---|---|
| Pebble-25M demo ROM (`benchmarks/n64/pebble25_demo/`, ROM sha `adabc417…`, 20,414,464 B) built and staged | yes — embeds the **W6** pack `w6g64.t64p` (sha `65a59682…`, 20,024,832 B); needs 8 MiB (fails `no_expansion_pak` on stock), heap top `0x807C0000`, top 256 KiB stack |
| Pebble-25M physical tok/s, RAM high-water | **not measured** — PEBBLE_* never observed; `physical_measurement_taken: false` in both 2026-11-27 attempt receipts (see below) |
| Pebble-25M host harness, same W6 pack (`benchmarks/n64/pebble25_demo/host_demo.c`) | **MEASURED-HOST 28.797 ms/token mean, 27.6 median** (100 tokens, 5 prompts × 20, min 25.361 / max 45.233; PI simulated in RAM, so PI share 3 % is not an N64 number) — log `AI_Agent_Runtime/tmp/opencode/pebble_host_demo.log`, pack sha `65a59682…` |
| Pebble-25M N64 cost of the **staged ROM** (W6 pack, FP32 SSM/conv state) | **0.969924 s/token = 1.031 tok/s** ANALYTIC (ledger W6 base row, `PLAN-25M-OPTIMIZATION.md` §5); this is the number mode C below tests |
| Pebble-25M N64 cost of the adopted λ=0.01 mixed pack (18,361,720 B) | 0.761267 s/token = 1.314 tok/s ANALYTIC; **not in the staged ROM** — measuring it needs a ROM rebuild with that pack |
| PEBBLE-25M reduced-resident variants (W6 SSM F16/KV INT8/conv F16) | 0.834565 s/token ANALYTIC; also not built |
| Tiny-2.1 on any N64 | not ported |
| Proposed TN sizes below | not built, not trained, not measured |

Sample text from the measured-host W6 run (greedy, 20 tokens per prompt, same pack as the ROM):
`Once upon a time there was a small` → `town called Harmonyville. In 1847, a group of people`;
`The old lighthouse keeper` → `, who was a fellow of the Royal Society, was awarded`. That is the
same coherent-but-repetitive behaviour the fp32 host reference recorded
(`web-runs/t64-pebble-realckpt-20261124/RESULT.md` §4), not a quantization artefact.

Two physical attempts on 2026-11-27 (ROM shas `518d1a1a…` with heap rows, `dafbd45f…` adding a
2 s-delayed `PEBBLE_BOOT` row) uploaded and started the debug channel, but the guest never printed
a single row across 19.6 min and 3.7 min captures. The deployer reported `no response for [Halt]` /
`[Reboot] AUX message` and teardown reported "console did not reboot; power cycle needed". That is
the signature of a console that is not executing, not of a slow ROM; a power-on/power cycle is the
next step. A third probe at 12:2xZ (no upload: `sc64_console_reset.py --no-park`, AUX reboot only)
also went unacknowledged while the cart still answered identify (`SCv2`). Receipts:
`Tensor64-Private/results/20261127T091512Z-pebble25-physical/` and
`…/20261127T100302Z-pebble25-bootdiag/`. The demo now prints `PEBBLE_MEM` (newlib
arena/uordblks/fordblks after init and after generation) and `PEBBLE_BOOT` (build, installed RDRAM)
so the first successful run reports the owner-asked RDRAM high-water directly.

## 1. Hardware budgets of record

### 1.1 Memory

| resource | stock | Expansion Pak |
|---|---|---|
| RDRAM | 4 MiB | 8 MiB |
| cart SDRAM / ROM image | SD-card backed, not a 4 MiB limit | same |
| PI DMA rate | 19.468 MB/s reference (2.4078 ticks/B) MEASURED-PHYS; 14.76 MB/s with 64 KiB chunks at pwd=5 | same |
| SD random 512 B read | p50 0.889 ms, p99.9 1.19 ms MEASURED-PHYS (200 k reads) | same |

Pebble-25M at 128 context consumes **7,505,280 B fixed resident** (SMM state FP32 3,735,552; runtime
scratch/stage/stack/safety 1,980,480; KV fp16 622,592; conv ring 141,312; controls 233,944; W6
scales 791,400), leaving 883,328 B to pin weights — the staged ROM pins 866,240 B of the W6 pack and
streams the remaining ~19.16 MB/token. That is why the 25M pack needs the Expansion Pak. The adopted
λ=0.01 mixed pack is smaller (18,361,720 B, ~14.8 MB/token streamed) but is not the pack in the
staged ROM.

### 1.2 Compute rates (what a port is priced at)

| engine | rate | evidence |
|---|---:|---|
| VR4300 scalar C GEMV, int8 | **4.3 MMAC/s** | MEASURED-PHYS, ROM 2 v4 (2026-10-19), router-sized row |
| VR4300 scalar C GEMV, int4 | 3.6 MMAC/s | MEASURED-PHYS, same |
| VR4300 per-element GEMV, small rows | **1.72 MMAC/s** | MEASURED-PHYS, MoE expert stream (2026-10-21): 32-column CPU tail of the 672-wide down GEMV took 9.54 ms for 16,384 MAC; the whole GEMV is 12.25 ms |
| VR4300 INT4 GEMV under RSP traffic | 2.2 MMAC/s | MEASURED-PHYS, W7 P3 (2026-10-20) |
| RSP scaled int4 GEMV (resident) | **120.7–129.4 MMAC/s** | MEASURED-PHYS, ROM 1a (2026-10-19) |
| CPU cold-cache RDRAM stream | 34.8 MB/s | MEASURED-PHYS |
| CPU read/modify/write | 12.2 MB/s best | MEASURED-PHYS |
| PI + CPU overlap | CPU ×1.003, stream ×1.037 under full PI load | MEASURED-PHYS |

Caveat carried into every row below: 4.3 MMAC/s is the **best** scalar-CPU GEMV number measured, on a
router-sized row. Two independent physical results put the per-element CPU tail at **1.72 MMAC/s**
(32-column tail of a 672-wide down GEMV) and CPU INT4 under RSP traffic at **2.2 MMAC/s**, so both CPU
columns are shown: 4.3 is the optimistic bound, 1.72 the pessimistic floor. The streamed rows are
`max(bytes/PI, MACs/RSP)` and exclude per-layer launch and overlap costs, so they are
**lower bounds**.

## 2. Candidate geometries

All three new sizes are attention-only, pre-norm, ReLU MLP, tied head, learned positions, int8 per-row
weights — the Tiny block, with a small BPE instead of a byte vocabulary. Exact arithmetic is
reproducible: `python3 scripts/tiny_n64_sizing.py`.

| model | V | D | L | HID | params | MAC/token @128 | int8 B | int4 B | KV B | resident B | 4 MB res | 8 MB res | 4 MB stream | 8 MB stream |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|:--:|:--:|
| Tiny 2.1 (reference) | 97 | 96 | 4 | 256 | 366,528 | 377,952 | 384,880 | 194,730 | 196,608 | 3,021,744 | yes | yes | yes | yes |
| **TN-1M** | 1024 | 160 | 4 | 416 | 1,127,840 | 1,146,880 | 1,161,356 | 599,178 | 327,680 | 3,929,292 | **no**¹ | yes | yes | yes |
| **TN-3M** | 1024 | 224 | 6 | 560 | 2,970,464 | 2,996,224 | 3,034,892 | 1,578,072 | 688,128 | 6,163,276 | no | yes | yes | yes |
| TN-4M (variant) | 1024 | 256 | 6 | 640 | 3,837,184 | 3,866,624 | 3,910,156 | 2,038,516 | 786,432 | 7,136,844 | no | yes | yes | yes |

¹ TN-1M's 3,929,292 B resident + the built engine's 285,656 B code (text+data+bss) = 4,214,948 B,
20,644 B **over** 4 MiB — the earlier "~260 KiB left" counted 265,012 B for code but the current
`pebble25_demo.elf` needs 285,656 B. TN-1M CPU-resident therefore needs 8 MB, or a measured ~21 KB
code cut. The 4 MB streamed rows do include the same code term and still fit.

`resident` = int8 model + fp16 KV at 128 + the same 2,440,256 B fixed engine term the Pebble ledger
carries (scratch/stage/stack/safety). `stream` = KV + fixed + 512 KiB pin/scratch, i.e. weights stay
on the cart. The 4/8 MB fit columns add the 285,656 B engine code on top of either floor.

### 2.1 Priced decode (ANALYTIC)

| model | CPU int8 ms/tok @4.3 | CPU tok/s | CPU int8 ms/tok @1.72 | CPU tok/s | RSP+PI int8 ms/tok | int8 tok/s | RSP+PI int4 ms/tok | int4 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny 2.1 | 88 | 11.4 | 220 | 4.55 | 20 | 50.6 | 10 | 100 |
| TN-1M | 267 | 3.75 | 667 | 1.50 | 60 | 16.8 | 31 | 32.5 |
| TN-3M | 697 | 1.44 | 1742 | 0.57 | 156 | 6.41 | 81 | 12.3 |
| TN-4M | 899 | 1.11 | 2248 | 0.44 | 201 | 4.98 | 105 | 9.55 |
| Pebble-25M **staged ROM** (W6 pack) | — | — | — | — | **970 (W6 base)** | **1.03** | 509 (uniform W4, not built) | 1.96 |
| Pebble-25M adopted λ=0.01 mixed pack | — | — | — | — | 761 (not built) | 1.31 | — | — |

Two regimes are available and they are different products:

- **CPU-resident** (model in RDRAM, no PI weight stream): simple, no RSP microcode, but 1.5–3.8
  tok/s for 1 M params and 0.57–1.4 tok/s for 3 M at the two measured CPU GEMV rates. This is the
  Tiny-2.1-native path.
- **RSP+PI streamed** (Pebble-style pack, RSP GEMV): 6–17 tok/s at 1–3 M params int8, 10–32 tok/s
  int4. Needs the Pebble pack builder, a W4/W8 RSP kernel and the streaming schedule; the
  per-command RSP overhead means whole rows/layers per command, and the streamed rows above are
  lower bounds.

The speed inversion is the point: at 3 M params the streamed path is 4.5–9× the CPU path at either
CPU rate, and it is the only path with headroom above 1 tok/s at ≥3 M params. For a first console
demo, TN-1M CPU-resident is the lowest-risk target.

## 3. Fit and cart packaging

- **ROM/pack size** is bounded by the SD card and the loader, not 4 MiB. A TN-1M int8 pack is
  1.16 MB; TN-3M 3.03 MB. Loading 3 MB once at 0.889 ms/512 B is ~5.2 s (random small reads), or
  ~0.2 s at PI streaming rates with large DMA chunks — both acceptable one-time costs, and the
  loader should use ≥32 KiB reads.
- **Resident** mode needs the whole int8 pack in RDRAM: TN-1M on 8 MB is comfortable; TN-3M needs
  8 MB (Expansion Pak) and ~1.3 MB headroom. **Streamed** mode fits 4 MB for every row in the table.
- int4 halves the pack and buys 1.5–1.9× speed but costs fidelity: for Pebble-25M, uniform W4
  raises KL from 8.88e-3 (W6) to 1.65e-1 and drops argmax from 0.917 to 0.813. Expect the same
  order of loss at 1–3 M params. Use int8 for the first TN build; int4 is the speed knob after the
  int8 path is measured.

## 4. Expected quality vs Pebble

Published card numbers (public `basically-ai/Pebble-25M`, zero-shot MC, **not independently
checked by us**):

| benchmark | Pebble-25M | Pebble-10M | random |
|---|---:|---:|---:|
| PIQA | 59.25 | 58.43 | 50.00 |
| ARC-Easy | 38.17 | 37.29 | 25.00 |
| ARC-Challenge | 18.60 | 18.60 | 25.00 |
| HellaSwag | 27.62 | 26.81 | 25.00 |
| ArithMark-2.0 | 27.60 | 27.64 | 25.00 |
| ArithMark-3.0 | 33.80 | 32.80 | 25.00 |

Pebble-25M is 24.5M unique params trained on **25B tokens** (1,020 tokens/param) on a six-source
mix (FineWeb-Edu 30 %, DCLM 20 %, Cosmopedia-v2 15 %, FineMath-4+ 15 %, FinePhrase 12 %, NPset 8 %).
That mix, not just the size, is a large part of the card result.

Projections for the TN sizes (PROJECTION; wide bands; no run exists):

| model | training tokens | tokens/param | expected |
|---|---:|---:|---|
| TN-1M | 1 B | 887 | grammatical short narrative, narrow domain; templated QA if the mix includes it. PIQA/HellaSwag likely near random; clearly below Pebble-10M |
| TN-3M | 3 B | 1,010 | short-story coherence, simple factual prose; still below Pebble-10M on general benchmarks (3.3× fewer params, attention-only at 128 ctx, one source family) |
| TN-4M | 3 B | 782 | as TN-3M with a little more capacity; best quality of the attention-only family |
| Pebble-25M λ=0.01 pack | already trained | 1,020 | card numbers minus quantization loss (held-out KL 0.0159, argmax 175/192); measured host decode coherent-but-repetitive |
| Pebble-10M | already trained | ~? (not published) | card numbers above; no N64 pack priced yet (fp32 checkpoint 44.28 MB) |

Honest ordering to expect on general language: **TN-1M < TN-3M ≈ TN-4M < Pebble-10M < Pebble-25M**,
with the caveat that TN models trained on the same tokenizer and a curated narrative mix can beat
Pebble on *that* narrow domain while losing the benchmarks.

## 5. Training plan

### 5.1 Data

Available and admitted (`corpus_admission_p2_v1`, private):
**851,765,788 unique TRAIN content tokens**, 789,952 documents, 3.62 GB original UTF-8, frozen
tokenizer `21e89114`; within-TRAIN exact/canonical duplicates removed, DEV 240 / EVAL 240 held out
(byte-identical to P1), benchmark/panel screens rerun, independent streaming checker **PASS**.
Composition: **DCLM-EDU 100 % of tokens**, 314,959 upstream site families. Topic shares versus
curriculum targets: retro_games_hardware 0.798 % vs 35 %, science_nature 40.86 % vs 25 %,
english_narratives 12.18 % vs 20 %, grounded_conversation 46.17 % vs 15 %, ultra_persona 0.001 % vs
5 % — **all five mix targets are unmet** (`ADMISSION.md`: "Targets 35/25/20/15/5% remain unmet";
science overshoots as the others undershoot). The admission's own residuals also say: within-TRAIN
near-duplicate/semantic independence is **not** claimed, the semantic screen is thresholded and
bounded (not a clean-data claim), and the unrelated Q16/Lightning-16K disjointness receipt still
holds a leakage hold open for teacher comparison (`lightning16k_disjointness_receipt_v1`).

Consequence: this corpus is good for general English, poor for the retro/N64-persona goal. Two
options, both cheap at TN scale:

- **A (recommended for the first build):** train on the admitted 851.8M tokens once, 1 epoch, then
  a ~10 % replay of a curated narrative/facts set (TinyStories-style or our own facts) — TN-1M at
  ~0.85B tokens is inside one epoch.
- **B (general):** TN-3M needs ~3B tokens, i.e. ~3.5 epochs of the admitted set. Repeating 3.5×
  costs quality; either extend admission or accept the repetition and report it.

Tokenizer: train a 1,024-token BPE on the admitted TRAIN bytes only (DEV/EVAL untouched), with
byte fallback. Do not reuse Lightning-16k: at 16K the tied embedding alone would be 2.6M params at
D=160 — larger than TN-1M.

### 5.2 Compute (ANALYTIC-ESTIMATE)

Rule: 6·N·D FLOPs, 25 % MFU on one RTX 4090 (82.6 TFLOP/s bf16 dense → 20.65 TFLOP/s effective).
Small-model runs are launch-bound, so treat these as **±2–3×**.

| model | tokens | FLOPs | GPU-hours (1×4090) |
|---|---:|---:|---:|
| TN-1M | 1 B | 6.8e15 | **0.09** |
| TN-3M | 3 B | 5.4e16 | **0.72** |
| TN-4M | 3 B | 6.9e16 | **0.93** |
| Pebble-25M (reference) | 25 B | 3.7e18 | ~50 (published run on unknown hardware) |

At these sizes **compute is free and evaluation is the cost**: the work is the tokenizer, the data
mix, and a held-out panel that is not template-shaped. A TN-1M arm is minutes; a 3-seed TN-3M sweep
is under a day on WRX80.

### 5.3 Recipe to copy from Tiny

Answer-masked or document-level loss as appropriate; AdamW 2e-3 peak, 200-step warmup, cosine/WSD
decay, grad clip 1.0, bs 64 length-bucketed; int8 fake-quant (per-row absmax) in the last 10 % of
training so the exported pack matches the trained function; export to the same `TNY2` layout so the
existing Tiny loader/tools apply.

## 6. SC64 console run plan

Any console step needs the central SC64 hold/lease (`b-fqvur.1` enforcement, cart currently idle;
last hold released 2026-11-26T08:46Z).

1. **Host oracle first.** Build a C reference for the exact TN geometry (int8 per-row, int32
   accumulate, deterministic), emit 32 token ids + logit CRCs. Gate: host C == PyTorch int8 copy
   bit-exact (the Tiny `quantized_copy` path).
2. **Pack.** `scripts/build_pebble_pack.py` lineage or a TN packer; pin the pack sha; one int8 file
   (1.16–3.03 MB).
3. **ROM.** `t64_crash_recovery_install()` + `t64_status_init()` as every benchmark ROM does
   (a ROM without the status screen leaves the TV on No Signal); per-token `T64BENCH` UART lines:
   token id, ticks, PI wait ticks, PI bytes, RDRAM high-water, phase.
4. **Mode A (CPU-resident).** Decode 64 greedy tokens at ctx 128, three sessions; acceptance:
   bit-exact ids/CRCs vs oracle; median tok/s; session spread ≤ 1 %. Session ~20 min including
   upload.
5. **Mode B (RSP+PI).** Same gate plus PI-wait accounting; compare to the streamed lower bound in
   §2.1 and record the gap (launch/overlap costs) rather than tuning it away.
6. **Mode C (Pebble-25M).** Run the already-built demo ROM under the same telemetry. It embeds the
   **W6** pack, so the frozen prediction is **0.969924 s/token (1.03 tok/s)**, not the λ=0.01
   0.761; state both and report which pack was measured. This is the cheapest new physical fact in
   the programme and should precede any TN training spend. Measuring the λ=0.01 pack is a second,
   later session after a ROM rebuild with `pack.t64p` swapped (18,361,720 B).
7. **Lease.** One SC64 session per mode, ≤ 45 min each; console reset/park after each
   (`sc64_console_reset.py`); results under `/Volumes/NVM/Tensor64-Private`.

## 7. Risks

| risk | effect | mitigation |
|---|---|---|
| scalar CPU GEMV on 160–256-wide rows is slower than 4.3 MMAC/s (measured tail/overlap rates: 1.72–2.2) | TN CPU rows 2–2.5× worse than the optimistic column | measure one same-shape GEMV before committing; prefer RSP path for TN-3M |
| attention-only at 128 ctx vs Pebble's Mamba2 hybrid | quality per param worse; KV/attention cost grows with t | accept for TN-1M; consider a Mamba2 block swap only if quality gate fails |
| tokenizer trained on TRAIN-only bytes drifts from any later corpus extension | re-encode cost | freeze tokenizer sha with the pack; version it |
| 3.5× repetition for TN-3M | quality loss, overfit | extend admission or add held-out narrative set; report epochs |
| int8 KV / fp16 activations on N64 | numerical drift vs host oracle | gate on token ids over 64 steps, not per-logit equality |
| quality panel is template-shaped (Tiny's own eval) | inflated scores | use a held-out narrative + facts panel and the fixed bpb harness (`tiny_published_quality.md` lineage) |

## 8. Recommendation

1. **Run Pebble-25M physically first** (mode C): cheapest path from ANALYTIC to MEASURED-PHYS, and
   it calibrates every TN estimate. The staged ROM is W6, so predict **0.970 s/token (1.03 tok/s)**;
   λ=0.01 (1.31 tok/s) is a later rebuild.
2. **Build TN-1M int8, CPU-resident** as the low-risk N64-native demo (1.16 MB pack, 4/8 MB fit,
   1.5–3.8 tok/s ANALYTIC across the two measured CPU GEMV rates).
3. **Only then decide TN-3M**: it needs the RSP/PI pack path and 8 MB, but it is the first size
   where the model could plausibly be more than a demo (6.4 tok/s int8 streamed, ~3B tokens to
   train, <1 GPU-hour).
4. Keep **Pebble-25M** as the quality ceiling on the same console: W6 as built (1.03 tok/s ANALYTIC),
   λ=0.01 as the quality-optimal pack (1.31 tok/s ANALYTIC, 175/192 argmax).

## 9. Reproduce

```
python3 scripts/tiny_n64_sizing.py          # tables in §2
python3 scripts/tiny_n64_sizing.py --json   # same numbers
```

Rates are quoted from: `docs/research_notes/ULTRA_DECISION_LEDGER.md` 2026-10-19 entries (CPU/RSP
GEMV, PI), 2026-10-21 (MoE expert stream, per-element CPU GEMV 1.72 MMAC/s) and 2026-10-20 (W7 P3,
CPU INT4 GEMV 2.2 MMAC/s under RSP traffic), `2026-11-17_cpu_data_path_probe.md` (PI/SP),
`2026-11-17_n64_numerics_design_study.md` (2.4078 ticks/B), and the Pebble ledger
`PLAN-25M-OPTIMIZATION.md` §4–5 (resident terms, pack bytes, s/token, KL/argmax ladder). Pack and ROM
identity: `Tensor64-Private/working/pebble25-pack/w6g64.t64p` (sha `65a59682…`) and
`Tensor64-Private/results/20261126T084707Z-pebble25-demo/run_receipt.json`. Corpus:
`/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1/ADMISSION.md`.
