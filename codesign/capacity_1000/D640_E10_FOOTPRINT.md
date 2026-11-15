# D640 E10 footprint (b-a7fo.1 slice 3b/5), host-side bound; no stack paint measured

Build: /Volumes/NVM/Tensor64-Private/working/d640-synth/build_e10_sd4/g5l2 (590c6eec), ROM 66,813,952 B, rows on SD.
ares: ROM boots but never reaches the SRAM DONE envelope in 40 s (SC64 SD path not modeled by ares); no stack paint / heap sample available. Console run needed for peak stack.

| item | bytes | source |
|---|---:|---|
| ELF static end (link prefix) | 1,516,440 | audit_rdram_peak.py, elf_static_end 0x80172398 |
| D512 shipped link prefix | 1,418,568 | docs/research_notes/2026-11-10_rdram_ledger_v1.md |
| static growth D640 vs D512 | +97,872 | text 289,392 / bss 1,175,832 vs 241,104 / 1,129,928 |
| model RDRAM (deltas from 7,581,464 sampled) | 8,253,816 | model.rdram_ledger, DESIGN_WEB.md |
| model headroom to stretch 8,357,228 | 103,412 | |
| model + full static growth (pessimistic, may double count) | 8,351,688 | |
| headroom to stretch, pessimistic | 5,540 | |
| headroom to physical 8,388,608, pessimistic | 36,920 | |
| over strict 7,597,480 | +656,336 (model) | strict does not fit |
| stack | unmeasured | D512 painted ref 14,144 B (visitor_layout_v2), reserve 65,536 |

Verdict: stretch fits on the model (103,412 B) and on the pessimistic bound (5,540 B); peak stack/heap sample still needs one console run (--g3-stack-paint build already built).
SD rows: benchmarks/n64/g3_champ16k_runtime_v1/sd_rows_card.py (image/device/verify); 16384 rows, 10,752 two-sector, 0 mismatches; rows LBA 1,048,576..1,059,455.
