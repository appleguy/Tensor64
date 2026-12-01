# RESULT — gc-2czn.1 (Tiny 2.1 study) + gc-2czn.3 (upsized N64 design)

Seat `tensor64-lead`, 2026-11-27. Epic `gc-2czn`. Claims taken over from `tensor64-max` after its
lease expired (its ack: `gc-wisp-c42s6g3`; no draft or partial file existed).
Commit `83c0511ec` on canonical main. Nothing here is a console measurement.

## Deliverables (canonical, in the repo)

| bead | asked | delivered |
|---|---|---|
| gc-2czn.1 | layer-by-layer cost, why byte-level+facts QA works, failure modes, which dimensions scale best | `docs/research_notes/2026-11-26_tiny21_design_study.md` |
| gc-2czn.3 | 2–3 sizes with quality vs Pebble, training cost, ROM/RAM fit on 4/8 MB, SC64 run plan | `docs/research_notes/2026-11-26_n64_upsized_design.md` |
| both | reproducible arithmetic | `scripts/tiny_n64_sizing.py` (`python3 scripts/tiny_n64_sizing.py`, `--json`) |

## Headline numbers

Tiny 2.1 (exact, from the release shapes; checkpoint sha `16a3b456…`):
366,528 params, 377,952 MAC/token at ctx 128, 381,808 B int8 TNY2 export, 196,608 B int8 KV.

Held-out capability (`gc-2czn.2`, seat `claude-rc`): facts 28 %, tables 76 %, reverse 70/90 %,
unknown-animal refusal 86 %, out-of-corpus 0/5 sensible; exact trained questions 4/4, paraphrases
2/4. Verdict: template-bound letter generator, not general language.

Upsized candidates (ANALYTIC over MEASURED-PHYS rates):

| model | V | D | L | HID | params | MAC/tok | int8 B | resident @128 | 4 MB | 8 MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|:--:|
| TN-1M | 1024 | 160 | 4 | 416 | 1,127,840 | 1,146,880 | 1,161,356 | 3,929,292 | tight | yes |
| TN-3M | 1024 | 224 | 6 | 560 | 2,970,464 | 2,996,224 | 3,034,892 | 6,163,276 | stream only | yes |
| TN-4M | 1024 | 256 | 6 | 640 | 3,837,184 | 3,866,624 | 3,910,156 | 7,136,844 | stream only | yes |

Priced decode (ANALYTIC): TN-1M 1.5–3.8 tok/s CPU-resident (band spans the measured 4.3 and
1.72 MMAC/s scalar CPU GEMV rates), 16.8 int8 / 32.5 int4 tok/s streamed; TN-3M 0.57–1.4 CPU,
6.4 int8 / 12.3 int4 streamed. Pebble-25M reference on the same console ledger: the staged demo ROM
embeds the **W6** pack (20,024,832 B, sha 65a59682…) → 0.970 s/token, 1.03 tok/s; the adopted λ=0.01
mixed pack (18,361,720 B, held-out KL 0.01586, argmax 175/192) prices at 0.761 s/token, 1.31 tok/s
but is NOT in the ROM.

Training: corpus `corpus_admission_p2_v1` = 851,765,788 unique TRAIN positions, 789,952 docs,
checker PASS, DCLM-only and all five curriculum targets unmet. TN-1M = 1 epoch of it ≈ 0.09 GPU-hours
(6N·D, 25 % MFU on one 4090, ±2–3×, ANALYTIC-ESTIMATE); TN-3M needs ~3.5 epochs or more admission.

## What is measured vs analytic

- MEASURED-PHYS quoted: CPU GEMV 4.3 MMAC/s (router-sized), 1.72 MMAC/s (small rows), 2.2 (INT4
  under RSP traffic), RSP int4 GEMV 120.7–129.4 MMAC/s, PI 19.468 MB/s, SD 0.889 ms/512 B.
- ANALYTIC: every s/token and byte-fit row (measured rate × exact shape).
- NOT MEASURED: Pebble-25M on console (`physical_measurement_taken: false`; no `PEBBLE_*` log), any
  TN build/train/run, and every quality projection.

## Next actions this leaves (not done here)

1. Run the already-built Pebble-25M demo ROM under telemetry (mode C) — needs the SC64 lease.
2. Build TN-1M int8 CPU-resident; host C oracle gate, then mode A.
3. Decide TN-3M only after the RSP/PI pack path exists.
