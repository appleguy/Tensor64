## Web quality architecture review (2026-11-14)

Recommend: D640 / FFN 576 shared + 512 expert / E10 top1 / rank128 / ctx256 / ring3/3 / input rows on SD (**918.455 ms SIM upper**, **44,104,192 active / 132,577,792 total core params**). **Fallback:** D640 / 576+384 / E12 / ring3/3 / cart input, **852.676 ms SIM upper**, 41,659,392 / 122,760,192 params.
Changed: `DESIGN_WEB.md` audits RDRAM residents, SD head/input/ring/KV reclaim, stretch safety, quality priorities and the 3-seed A/B pilot. `model.py` adds an additive resident ledger and fixes exact 34-byte-row Engram SD bank size; `test_sweep.py` adds 3 guards. Corrected the old false claim that moving input embeddings to SD frees RDRAM: it frees **4,456,448 B cartridge SDRAM**, not RDRAM.
Verify: `PYTHONPATH=. .venv/bin/python -m pytest -q codesign/capacity_1000/test_sweep.py` (**12 passed, 1 skipped**); `PYTHONPATH=. .venv/bin/python -m compileall -q codesign/capacity_1000`; `git diff --check -- codesign/capacity_1000/`. Exact model, bank and Tick reproduction commands are in `DESIGN_WEB.md` §D.
Measured: **SHIPPED MEASURED-PHYS 778.213142 ms/token**, RDRAM sampled 7,581,464 B. Primary **SIM-UNVALIDATED** Tick upper 918.455 ms, 15,582,400 streamed B/token, analytic resident 8,253,816 B (**103,412 B stretch free**, 134,792 B physical free), **~800.515 ms PI demand / 918.455 = 87.15% modeled PI demand/cadence, NOT physical utilization**. Primary ctx512 **SIM upper 1,098.460 ms**, RDRAM **8,950,136 B**, physically infeasible at present. Actual 1× Engram bank 429,504,512 B; 1.5× image 644,255,744 B, above a hypothetical 512 MiB allocation.
Next: Once audited SFT/chat supply exists, run the **3 matched independent-seed, 2-arm, 50M-token/arm** screen with frozen blind and keyed scorecards before any full retrain; separately host-validate SD input and linked stretch footprint. No console, GPU, flash or model server used.

---

Done: sweep built, calibrated, run (9495 geometries, 2160 timing keys → 429 Tick replays x lower/upper). I ran no console, no GPU.

Commits: see git log lane (cherry-pick of WIP 12704d73 + csv fix + results). Test: `PYTHONPATH=. .venv/bin/python -m pytest -q codesign/capacity_1000/test_sweep.py` → 9 passed, 1 skipped. Re-run: `PYTHONPATH=. python3 -m codesign.capacity_1000.sweep [--quick]` (needs simpy: Tensor64/.venv; full ~8 min).

## Calibration
Shipped G2-B (d512, ffn 704/640, E10, rank128, ring 3/3) replays at lower 809.1 / upper 809.8 ms vs physical 778.2 → +4.1%/+4.0% over. Tick held-out error on record (tick_e2e/REPLAY_GAP.md): +3.05% (kv 191.5: 800.8 vs 777.1; outside ±2%), kv-slope under-predicted ~14 ms. So sweep ms is accurate to ~±4%; `ms_anchored` = ms_upper x 778.2/809.8 (anchored to the shipped point). All non-shipped rows are SIM-UNVALIDATED / EXTRAPOLATED (geometry-scaled prices, codesign/capacity_1000/tick_scale.py over the validated two-token graph). Ceiling applied to the UPPER profile.

## Headline
The 1000 ms ceiling is NOT the binding constraint; RDRAM fit is. Shipped core has 16016 B strict headroom, so most wider d_model/ffn_shared/head_rank rows require stretch RDRAM or a ring/head/KV redesign. Moving input embeddings to SD frees cartridge SDRAM, **not RDRAM**. Time headroom (~222 ms ≈ +4.3 MB raw) is not reachable on bytes alone: Pareto max active params is ~+9% (strict) to +18% (stretch) over shipped, at 925–990 ms upper. Experts are cheap (SC64 SDRAM, top-1, not streamed per extra expert): total params grow most by expert count at narrower ffn_expert (to 135–137M).

## Pareto set at <=1000 ms upper — strict RDRAM tier (n=24)
| d | ffn_sh | ffn_ex | E | rank | eng | ring | strm MB/tok | lower | upper | RDRAM tier (hdrm B) | SC64 MB | SD B/tok | binding time | next-step limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 448 | 384 | 14 | 256 | 8 | 3/3 | 9.82 | 624 | 628 | strict (33168) | 53.6 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 448 | 384 | 16 | 128 | 8 | 3/3 | 9.82 | 624 | 628 | strict (1082000) | 58.5 | 4096 | PI bytes | d_model+: SDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 448 | 384 | 16 | 192 | 8 emb-SD | 3/3 | 9.82 | 625 | 629 | strict (537104) | 54.6 | 4608 | PI bytes | d_model+: SDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 576 | 384 | 14 | 192 | 8 | 3/3 | 10.81 | 662 | 667 | strict (280848) | 54.1 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 576 | 384 | 16 | 128 | 8 | 3/3 | 10.81 | 662 | 667 | strict (784784) | 59.5 | 4096 | PI bytes | d_model+: SDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 576 | 384 | 16 | 192 | 8 emb-SD | 3/3 | 10.81 | 663 | 667 | strict (239888) | 55.6 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 704 | 384 | 12 | 192 | 8 | 3/3 | 11.81 | 702 | 705 | strict (24592) | 49.1 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 704 | 384 | 16 | 128 | 8 | 3/3 | 11.81 | 702 | 705 | strict (487568) | 66.6 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: SDRAM fit |
| 512 | 576 | 512 | 10 | 192 | 8 | 3/3 | 11.81 | 707 | 711 | strict (65552) | 52.0 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 576 | 512 | 12 | 192 | 8 emb-SD | 3/3 | 11.81 | 707 | 712 | strict (24592) | 55.5 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 448 | 640 | 10 | 192 | 8 emb-SD | 3/3 | 11.81 | 713 | 717 | strict (65552) | 62.6 | 4608 | PI bytes | d_model+: RDRAM fit |
| 512 | 832 | 384 | 16 | 128 | 8 | 3/3 | 12.80 | 754 | 754 | strict (190352) | 66.7 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: SDRAM fit |
| 512 | 576 | 512 | 4 | 256 | 8 | 3/2 | 11.81 | 789 | 791 | strict (39824) | 28.7 | 4096 | PI bytes | d_model+: RDRAM fit |
| 640 | 448 | 384 | 12 | 128 | 8 | 3/3 | 13.11 | 798 | 803 | strict (35504) | 58.2 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; experts+: SDRAM fit |
| 512 | 704 | 640 | 10 | 128 | 8 | 3/3 | 13.79 | 809 | 810 | strict (16016) | 66.7 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: SDRAM fit; experts+: SDRAM fit |
| 512 | 960 | 384 | 16 | 128 | 8 | 3/2 | 13.79 | 859 | 862 | strict (190352) | 66.8 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: SDRAM fit |
| 640 | 448 | 384 | 6 | 192 | 8 | 3/2 | 13.11 | 869 | 872 | strict (11600) | 36.3 | 4096 | PI bytes | d_model+: RDRAM fit |
| 640 | 448 | 384 | 14 | 128 | 8 emb-SD | 3/2 | 13.11 | 870 | 873 | strict (355824) | 62.8 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; experts+: SDRAM fit |
| 512 | 704 | 640 | 8 | 192 | 8 | 3/2 | 13.79 | 906 | 909 | strict (7440) | 53.0 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; experts+: SDRAM fit |
| 512 | 1088 | 384 | 10 | 128 | 8 | 3/2 | 14.78 | 910 | 913 | strict (16016) | 45.5 | 4096 | PI bytes | d_model+: RDRAM fit |
| 640 | 576 | 384 | 12 | 128 | 8 | 3/2 | 14.34 | 927 | 930 | strict (35504) | 59.4 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; experts+: SDRAM fit |
| 512 | 960 | 512 | 12 | 128 | 8 | 3/2 | 14.78 | 929 | 932 | strict (74128) | 66.8 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: SDRAM fit; experts+: SDRAM fit |
| 512 | 832 | 640 | 10 | 128 | 8 emb-SD | 3/2 | 14.78 | 954 | 957 | strict (214160) | 62.4 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_shared+: PI bytes (ms>1000); ffn_expert+: SDRAM fit; experts+: SDRAM fit |
| 640 | 448 | 512 | 10 | 128 | 8 emb-SD | 3/2 | 14.34 | 957 | 960 | strict (210544) | 62.4 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_shared+: PI bytes (ms>1000); ffn_expert+: SDRAM fit; experts+: SDRAM fit |

Recommended (strict):
- **balanced_margin_75ms**: d=512 ffn_sh=960 ffn_ex=384 E=16 rank=128 ring=3/2 embed_on_sd=False → active 38.4M (shipped 38.3M), total 126.8M, stream 13.79 MB/tok, 859/862 ms (lower/upper), anchored 830; RDRAM strict; binding time: PI bytes (82% of cadence); growth blocked by: d_model+1: RDRAM fit; ffn_expert+1: SDRAM fit; head_rank+1: SDRAM fit
- **max_active**: d=640 ffn_sh=576 ffn_ex=384 E=12 rank=128 ring=3/2 embed_on_sd=False → active 41.7M (shipped 38.3M), total 122.8M, stream 14.34 MB/tok, 927/930 ms (lower/upper), anchored 898; RDRAM strict; binding time: PI bytes (79% of cadence); growth blocked by: d_model+1: RDRAM fit; ffn_expert+1: SDRAM fit; experts+1: SDRAM fit
- **max_capacity**: d=640 ffn_sh=448 ffn_ex=384 E=14 rank=128 ring=3/2 embed_on_sd=True → active 39.2M (shipped 38.3M), total 135.1M, stream 13.11 MB/tok, 870/873 ms (lower/upper), anchored 841; RDRAM strict; binding time: PI bytes (77% of cadence); growth blocked by: d_model+1: RDRAM fit; ffn_expert+1: SDRAM fit; experts+1: SDRAM fit

## Pareto set at <=1000 ms upper — stretch RDRAM tier allowed (n=34); needs owner OK on stretch
| d | ffn_sh | ffn_ex | E | rank | eng | ring | strm MB/tok | lower | upper | RDRAM tier (hdrm B) | SC64 MB | SD B/tok | binding time | next-step limit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 448 | 384 | 14 | 256 | 8 | 3/3 | 9.82 | 624 | 628 | strict (33168) | 53.6 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 448 | 384 | 16 | 128 | 8 | 3/3 | 9.82 | 624 | 628 | strict (1082000) | 58.5 | 4096 | PI bytes | d_model+: SDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 448 | 384 | 16 | 256 | 8 emb-SD | 3/3 | 9.82 | 625 | 629 | stretch (-7792) | 55.2 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 576 | 384 | 14 | 256 | 8 | 3/3 | 10.81 | 662 | 667 | stretch (-264048) | 54.6 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 576 | 384 | 16 | 256 | 8 emb-SD | 3/3 | 10.81 | 663 | 667 | stretch (-305008) | 56.2 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit |
| 512 | 704 | 384 | 14 | 256 | 8 | 3/3 | 11.81 | 702 | 705 | stretch (-561264) | 55.6 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; experts+: SDRAM fit |
| 512 | 704 | 384 | 16 | 256 | 8 emb-SD | 3/3 | 11.81 | 703 | 706 | stretch (-602224) | 63.3 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit |
| 512 | 832 | 384 | 8 | 256 | 8 | 3/3 | 12.80 | 754 | 754 | stretch (-735600) | 38.7 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; experts+: RDRAM fit |
| 512 | 832 | 384 | 14 | 192 | 8 | 3/3 | 12.80 | 754 | 754 | stretch (-313584) | 56.1 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: RDRAM fit; experts+: SDRAM fit |
| 512 | 704 | 512 | 8 | 256 | 8 | 3/3 | 12.80 | 754 | 755 | stretch (-735600) | 45.6 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; experts+: RDRAM fit |
| 512 | 832 | 384 | 16 | 192 | 8 emb-SD | 3/3 | 12.80 | 754 | 755 | stretch (-354544) | 62.8 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: RDRAM fit |
| 512 | 576 | 640 | 8 | 256 | 8 | 3/3 | 12.80 | 757 | 760 | stretch (-735600) | 52.5 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; experts+: RDRAM fit |
| 512 | 448 | 768 | 8 | 256 | 8 emb-SD | 3/3 | 12.80 | 761 | 762 | stretch (-735600) | 55.0 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; experts+: RDRAM fit |
| 640 | 448 | 384 | 10 | 192 | 8 | 3/3 | 13.11 | 798 | 803 | stretch (-462320) | 51.2 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit |
| 640 | 448 | 384 | 12 | 128 | 8 | 3/3 | 13.11 | 798 | 803 | strict (35504) | 58.2 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; experts+: SDRAM fit |
| 640 | 448 | 384 | 14 | 192 | 8 emb-SD | 3/3 | 13.11 | 799 | 804 | stretch (-564720) | 63.3 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: SDRAM fit |
| 640 | 576 | 384 | 6 | 192 | 8 | 3/3 | 14.34 | 850 | 853 | stretch (-731440) | 37.5 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 640 | 576 | 384 | 12 | 128 | 8 | 3/3 | 14.34 | 850 | 853 | stretch (-336016) | 59.4 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: RDRAM fit; experts+: SDRAM fit |
| 640 | 448 | 512 | 6 | 192 | 8 | 3/3 | 14.34 | 853 | 856 | stretch (-731440) | 43.7 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 640 | 448 | 512 | 10 | 128 | 8 emb-SD | 3/3 | 14.34 | 854 | 857 | stretch (-284816) | 62.4 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_expert+: SDRAM fit; head_rank+: RDRAM fit; experts+: SDRAM fit |
| 640 | 448 | 384 | 14 | 256 | 8 emb-SD | 3/2 | 13.11 | 870 | 873 | stretch (-742224) | 63.9 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; experts+: RDRAM fit |
| 640 | 448 | 640 | 6 | 128 | 8 | 3/3 | 15.58 | 917 | 918 | stretch (-553936) | 50.6 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit |
| 640 | 576 | 512 | 8 | 128 | 8 | 3/3 | 15.58 | 917 | 918 | stretch (-605136) | 54.3 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: SDRAM fit |
| 640 | 704 | 384 | 12 | 128 | 8 | 3/3 | 15.58 | 917 | 918 | stretch (-707536) | 66.7 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: SDRAM fit |
| 640 | 448 | 640 | 8 | 128 | 8 emb-SD | 3/3 | 15.58 | 918 | 918 | stretch (-605136) | 62.4 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: SDRAM fit |
| 640 | 576 | 512 | 10 | 128 | 8 emb-SD | 3/3 | 15.58 | 918 | 918 | stretch (-656336) | 62.6 | 4608 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: SDRAM fit |
| 512 | 1216 | 512 | 4 | 128 | 8 | 3/3 | 16.76 | 975 | 976 | stretch (-752752) | 32.5 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 512 | 1088 | 640 | 4 | 128 | 8 | 3/3 | 16.76 | 975 | 976 | stretch (-752752) | 35.5 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 512 | 960 | 768 | 4 | 128 | 8 | 3/3 | 16.76 | 975 | 976 | stretch (-752752) | 38.5 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 512 | 832 | 896 | 4 | 128 | 8 | 3/3 | 16.76 | 975 | 976 | stretch (-752752) | 41.4 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 512 | 704 | 1024 | 4 | 128 | 8 | 3/3 | 16.76 | 975 | 976 | stretch (-752752) | 44.4 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 512 | 576 | 1152 | 4 | 128 | 8 | 3/3 | 16.76 | 975 | 976 | stretch (-752752) | 47.4 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 512 | 448 | 1280 | 4 | 128 | 8 | 3/3 | 16.76 | 976 | 976 | stretch (-752752) | 50.4 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |
| 640 | 704 | 384 | 6 | 192 | 8 | 3/2 | 15.58 | 985 | 988 | stretch (-731440) | 38.7 | 4096 | PI bytes | d_model+: RDRAM fit; ffn_shared+: RDRAM fit; ffn_expert+: RDRAM fit; head_rank+: RDRAM fit; experts+: RDRAM fit |

Recommended (stretch):
- **balanced_margin_75ms**: d=640 ffn_sh=576 ffn_ex=512 E=10 rank=128 ring=3/3 embed_on_sd=True → active 44.1M (shipped 38.3M), total 132.6M, stream 15.58 MB/tok, 918/918 ms (lower/upper), anchored 887; RDRAM stretch; binding time: PI bytes (87% of cadence); growth blocked by: d_model+1: RDRAM fit; ffn_shared+1: RDRAM fit; ffn_expert+1: RDRAM fit; head_rank+1: RDRAM fit; experts+1: SDRAM fit
- **max_active**: d=640 ffn_sh=704 ffn_ex=384 E=6 rank=192 ring=3/2 embed_on_sd=False → active 45.2M (shipped 38.3M), total 82.0M, stream 15.58 MB/tok, 985/988 ms (lower/upper), anchored 957; RDRAM stretch; binding time: PI bytes (81% of cadence); growth blocked by: d_model+1: RDRAM fit; ffn_shared+1: RDRAM fit; ffn_expert+1: RDRAM fit; head_rank+1: RDRAM fit; experts+1: RDRAM fit
- **max_capacity**: d=640 ffn_sh=448 ffn_ex=384 E=14 rank=256 ring=3/2 embed_on_sd=True → active 41.4M (shipped 38.3M), total 137.2M, stream 13.11 MB/tok, 870/873 ms (lower/upper), anchored 841; RDRAM stretch; binding time: PI bytes (77% of cadence); growth blocked by: d_model+1: RDRAM fit; ffn_shared+1: RDRAM fit; ffn_expert+1: RDRAM fit; experts+1: RDRAM fit

Columns: ring = shared/expert ring slots; emb-SD = input embeddings on SD (**frees SC64 cartridge SDRAM, not RDRAM**; adds one modeled 512 B SD sector per token, runtime not implemented); strm = INT4 active streamed bytes/token; RDRAM headroom in bytes vs strict tier (delta ledger); SC64 = full cartridge image in SDRAM; SD = Engram lookup bytes plus any modeled input-row sector (Engram 805M-parameter tables stay on SD). Full data: results/all_candidates.csv, summary.json.

## Unknowns
- Non-shipped ms is scaled-price replay, not measured; ±4% (calibration above), kv-slope under-predicted.
- Quality per byte is not estimated: sweep prices geometry, not accuracy.
- Stretch RDRAM tier and embed-on-SD change code paths (SD read latency per token not in the Tick graph beyond sd_bytes_token).
- Engram lookups >8 only as sensitivity (engram_sensitivity_ms_upper in CSV).

Next-difficulty: 4.0 architecture design needs quality-per-byte judgment (Web Extra High brief at codesign/capacity_1000/BRIEF.md)
