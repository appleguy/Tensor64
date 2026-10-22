# Task: PI DOM1 timing sweep probe ROM (agy Flash, t64-codesign reviews)

**Why.** CDB3 g5l2 is PI-bound: ~93.5 ms per F1344 layer load at LAT=5 PWD=5 PGS=15 RLS=1 (8 PI cycles per 16-bit word,
14.77 MB/s MEASURED-PHYS, `2026-10-14_trained_G3_PI_PWD5_physical_v1.md`). Nothing below PWD=5 was ever tested. SC64 RTL
(corpus `/Volumes/NVM/n64-research/n64-reference/flashcarts/sc64/source/fw/rtl/n64/n64_pi.sv:290-345`,
`fw/rtl/memory/memory_sdram.sv`) serves PI reads from a 4-word prefetch FIFO refilled by open-row SDRAM reads at 100 MHz, and
answers each /RD falling edge after a 2-flop synchronizer. ANALYTIC: PWD=4 -> 7 cycles/word (+14%), PWD=3 -> 6 (+33%).
If PWD=3 is clean, every streamed model gets ~1/3 more weight bytes per ms. This probe measures rate and byte-exactness per setting.

**Where.** Leased worktree `/Volumes/NVM/AI_Agent_Runtime/worktrees/Tensor64-codesign-pisweep-20261022`, branch
`agent/codesign-pisweep`. Commit there with `git commit -- <paths>` (git add new files first); never push, never `git add -A`.
New files only: `benchmarks/n64/pi_timing_sweep_probe/{main.c,Makefile,gen_payload.py}`,
`scripts/run_pi_timing_sweep_physical.py`, `experiments/t64_quality/{verify_pi_timing_sweep.py,test_pi_timing_sweep.py}`.
Template to copy from (read it first): `benchmarks/n64/sd_pi_overlap_probe/{main.c,Makefile}`, `scripts/run_sd_pi_overlap_physical.py`,
`experiments/t64_quality/{verify_sd_pi_overlap.py,test_sd_pi_overlap.py}`. DFS asset pattern: `benchmarks/n64/heldout_x5_v6/Makefile`.

## ROM contract
1. `main()` first line `t64_crash_recovery_install();`; link `crash_recovery.o` + `sc64aux.o`; `-fno-fast-math`; savetype sram256k.
2. Payload: `gen_payload.py` writes `payload.bin`, 4 MiB = 64 chunks x 64 KiB; chunk c is xorshift32 words (big-endian) seeded
   `0x9E3779B9 * (c + 1)` (nonzero). It goes into the ROM's DFS; the guest gets its cart address with `dfs_rom_addr("payload.bin")`
   (check 64 KiB-alignment or handle the offset). The guest regenerates the expected words itself (no CRC table).
3. Config sets, compile-time `-DT64_PI_SWEEP_SET=A|B|C` (`make SWEEP_SET=A`), tuples (LAT,PWD,PGS,RLS), run in this order:
   A: (5,5,15,1) ctrl, (5,4,15,1), (5,5,15,1) ctrl-again.
   B: (5,5,15,1), (5,4,15,1), (5,3,15,1), (5,5,15,1).
   C: (5,5,15,1), (5,3,15,1), (5,2,15,1), (5,1,15,1), (5,5,15,0), (2,3,15,1), (5,5,15,1).
4. Per config: write the 4 DOM1 registers (0xA4600014/18/1C/20), read back, then 8 passes x 64 chunks. Per chunk: invalidate the
   cached 64 KiB destination (`data_cache_hit_invalidate`), raw PI DMA (PI_DRAM_ADDR, PI_CART_ADDR, PI_WR_LEN = bytes-1), time it
   with CP0 Count from the WR_LEN write to PI_STATUS busy clear (timeout 2 s -> record and continue), interrupts disabled around the
   DMA. Then compare all 16,384 words with the regenerated expectation: count bad words, first bad (chunk, word), OR of
   (got ^ expected) bits, and count of bad words equal to the expected word at index-1 or index+1 (shift-like).
5. After each config restore (5,5,15,1), read back all four, and record a mismatch as `dom1_bad`.
6. **No USB/debugf, SD or SC64 register access while a non-control timing is active.** libdragon's USB log writes through the PI
   with whatever DOM1 timing is set. Print only after restoring (5,5,15,1).
7. Lines: `T64BENCH,PI_SWEEP_META,rom_build_id=..,set=..,configs=N,chunks=64,chunk_bytes=65536,passes=8,payload_seed=0x9E3779B9`;
   per config `T64BENCH,PI_SWEEP,cfg=i,lat=..,pwd=..,pgs=..,rls=..,readback_ok=0|1,dmas=512,timeouts=..,ticks_total=..,
   ticks_min=..,ticks_med=..,ticks_max=..,bytes=33554432,bad_words=..,bad_chunks=..,first_bad_chunk=..,first_bad_word=..,
   bad_bits_or=0x........,shift_like=..`; final `T64BENCH,PI_SWEEP_DONE,pass=0|1,dom1_bad=..` where pass = every control
   config has 0 bad words, 0 timeouts and readback_ok, and dom1_bad == 0. Errors in non-control configs are DATA, not a ROM failure.

## Runner + verifier
- Runner = copy of `run_sd_pi_overlap_physical.py` (sc64_session lock, park on exit, stdin kept open for `sc64deployer debug`),
  arg `--rom`, captures to `/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/<UTC>_<set>/`. After the DONE
  line and after stopping the debug process, run `sc64deployer info` and save it (`info_after.txt`); store the parsed
  `PI FIFO flags:` line (regex as `scripts/sc64_physical_harness.py:192`) in the receipt. Also run `info` once before upload.
- Verifier: parse META/PI_SWEEP/DONE, check the config list equals the set, 512 DMAs each, ROM build id; per config emit
  MB/s (decimal, 46,875,000 ticks/s: bytes*46.875e6/ticks_total/1e6) and the error fields; strict PASS = DONE pass=1 + complete.
- Host tests: payload determinism (first words of chunks 0 and 63 pinned), verifier PASS on a synthetic good log, FAIL on control
  bad_words>0 / missing config / missing DONE, and a non-control error that still PASSes with the error reported.

## Finish line (report this)
`make` for sets A, B, C succeeds with `N64_INST=/Users/tech/.local/share/n64-toolchain` (report the 3 ROM sha256s), host tests pass
(`python3 -m pytest -q experiments/t64_quality/test_pi_timing_sweep.py`), commits listed. No console, no SC64, no push, no WRX80.
Stop and report on anything you cannot do without guessing hardware behavior.
