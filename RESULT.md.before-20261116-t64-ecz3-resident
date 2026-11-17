Done: b-7bk.13 opt-in 160x32 status display (--g3-status-small); ROM A /Volumes/NVM/Tensor64-Private/working/b-7bk13-abba/build-A/g5l2/build/e2e_decoder_v1.z64 sha256 3aa89cda290266cdb1ed30e70fc69c9cf6812c0769529c4e791f78120592434e, ROM B (small) /Volumes/NVM/Tensor64-Private/working/b-7bk13-abba/build-B/g5l2/build/e2e_decoder_v1.z64 sha256 a3ce46f6f720f5127c6866735e2a09cd948aeb12fe9ea85bb42f338af0caf564; footprint 10,240 B small vs 40,960 B (+10,240 B strip bss) current vs 122,880 B legacy; staged ABBA script /Volumes/NVM/Tensor64-Private/working/b-7bk13-abba/abba.sh (not run, no console).

## What changed (commit 70190519)
- t64_status.c: `T64_STATUS_SMALL` (opt-in): 160x32 plane, ROM 8x8 font, no SD font load, 8-px strip. Phase, token index, ms/token, progress bar; drawn only between tokens via the existing per-token update call.
- Makefile `X5V6_STATUS_SMALL=1`, build_heldout_x5_v6.py env, build_g3_stream_decoder_v1.py `--g3-status-small`.
- rdram_ledger.py `--status-display-comparison` (+ test, 5/5 pass). Freed vs current: 40,960 B; vs legacy 256x240: 112,640 B. Ares ctx128 allocation: heap regions sit 0xA380 (41,856 B) lower in B.
- Flag OFF: t64_status.o byte-identical to HEAD (cmp). Whole-ROM bytes differ per commit (ROM_BUILD_ID/T64_SOURCE_SHA are embedded).

## Builds (both: runbook flags + --moe-gap 4:1775744, same gap so layouts match; same inputs as b-vi34-sft-rom, expected_sha256 equals the reference manifest)
- A = default (current 320x64 HUD). The brief says "current 256x240"; HEAD default is already 320x64, so arm A is HEAD default and 256x240 is reported from the ledger only.
- Runbook flags --moe-e/--ffn/--vocab/--engram/--moe-expert are rejected by the wrapper (fixed by it); omitted.

## Ares
- ctx128 synthetic --emu builds A and B: both "G3 SRAM/oracle check passed (emulator only)" (logs ares-ctx128-{A,B}.log, ROMs /Volumes/NVM/Tensor64-Private/working/b-7bk13-abba/emu128-{A,B}/g5l2/x5v6_g5l2.z64).
- Physical ctx256 ROM: ares times out at 900 s (needs SD); not checkable.

## Limitations
- Plane not solver-pinned: libdragon display_init heap-allocates the framebuffer (no external-buffer API). Footprint is recorded via the ledger, not a placer address. Pinning needs a custom VI init.
- Small mode applies to the G3 / x5v6 path only; other console ROM Makefiles (they use the 320x64 default through t64_status.c) were not wired.
- benchmarks/n64/common/test_t64_status.py fails on host cc (Mach-O section(".data"), stub lacks wait_ms/debug_init_sdfs); pre-existing, unrelated to this diff, no small-mode host test added.
- ABBA not executed (no console): ORDER A1 B1 B2 A2 A3 B3, 128/128 IDs+CRC vs expected-t75.txt via run_sustained_physical.py.
