# Weight-check probe (fast-PI per-pack check + slow re-read, protocol validation)

What this group of files is for: validate the owner-chosen runtime check for fast-PI (5,4,15,0) streamed weights
(owner selector 2026-10-24 "Per-pack CRC + re-read"): read a pack at fast timing, verify a stored check, on mismatch
re-read the same pack at the slow timing (5,5,15,1), verify again, restore fast timing. Design, hook points in
`heldout_x5_v6/x5v6_main.c`, bottom-up prices and the predictions this probe is held to:
`docs/research_notes/2026-10-24_fast_pi_per_pack_check_design_v1.md` (commit cf2785ed, predictions written before the build).

- `wc_checks.h` check functions shared by the ROM and the host oracle: crc32 slice-by-4, Fletcher-64, 8-lane 16-bit sum (the value an RSP `lqv`+`vaddc` sequence produces, computed here on the CPU), payload PRNG, fault injections.
- `main.c` ROM: 6 packs x 1,378,688 B from cart ROM, 3 check kinds x 4 phases (C clean, R recoverable, U unrecoverable, M modes).
- `gen_payload.py` payload.bin + checks.bin and independent Python references (zlib.crc32, numpy). `host_oracle.c` + `test_weight_check_probe.py`: native C vs Python, plus the detection matrix.
- `analyze_log.py` + `test_analyze_log.py`: fail-closed comparison of a log against the 12 predicted cells; PACK lines must reproduce PHASE counters and carry the PI timing at DMA issue (first read 5.4.15.0, re-read 5.5.15.1).
- `run_ares.py`, `ares_run.log`, `ares_analysis.json`: Ares capture (EMULATOR only). Build: `make` (N64_INST defaults to $HOME/.local/share/n64-toolchain). Tests: `make test`.

Evidence labels: the Ares log (ROM SHA256 04c4658eb6656e6e2783d908e97bb4a3805dc93b8025d22f29b43626ffb2532c) gives functional counts only (EMULATOR); its ticks are not N64 timing.
Injected faults are applied through the uncached alias AFTER a correct DMA: no real PI bit error was produced (PHYS: 0 errors in 2,816 MiB at fast timing).
Console run (HIL lock, strict verifier, no cold-start repeats) is a later step; it would add the PHYS ms/pack of each check kind and of the recovery event.
