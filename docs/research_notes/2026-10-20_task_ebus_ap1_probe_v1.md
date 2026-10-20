# Task: EBUS 9th-bit functional probe ROM A-P1 (2026-10-20 06:5x PDT)

From `t64-codesign`. Build + host tests only: no console, cart, USB, serial or SD access; do not run `scripts/run_*` or
`scripts/sc64_*` (I run it once on the console just before the owner's ~9:15 AM PDT reset window). Owner question (23:5x 10-19,
verbatim): "there are 9 bits per address in the RDRAM and there does exist a way to extract the extra bit, I believe. It's slow,
but how slow exactly? Could it still be useful?" Owner selector 10-20: "Run ~9:00 AM (Recommended)".

Read first: `docs/research_notes/2026-10-19_rdram_9th_bit_and_tuning_research_v1.md` Part A (A2-A5: MI_MODE EBUS bits, the
ares model, the **A-P1 case list and frozen predictions (a)-(g)**, decision rule); `docs/research_notes/2026-10-20_rdram_physical_answers_v1.md`
(measured uncached access 344-372 ns); `benchmarks/n64/rdram_geometry_probe/` (main.c, Makefile, verify_capture.py + test: copy
its structure, line/CRC style, start delay and META block) and `scripts/build_rdram_geometry_probe_v1.py`,
`scripts/run_rdram_probe_physical.py` (generic USB-log runner: make it run this ROM, or say what flag it needs). Source for EBUS
semantics: ares and libdragon in `/Volumes/NVM/n64-research/n64-reference/` (read the corpus AGENTS.md and skill
`n64-rdram-and-ri` first); quote locators in the receipt.

## Hard safety rules (in ares a cached access in EBUS mode freezes the bus; a freeze needs the owner's reset button)
1. `t64_crash_recovery_install()` is the first statement of `main()`.
2. Before any EBUS window: RSP halted and idle, PI idle, AI off, VI blanked (`VI_CONTROL = 0`, the same single write B-P2 v2 used),
   no rspq/display init.
3. Each EBUS window is a hand-written MIPS assembly routine (`.S`, `.set noreorder`), <= 512 B, 16-byte aligned, using only
   registers: no stack, no cached loads or stores, no calls, no exceptions possible (no unaligned or TLB-mapped addresses). All
   RDRAM accesses inside are uncached KSEG1 (0xA0xxxxxx) to one 4 KiB-aligned test buffer that holds no code, stack, telemetry or
   framebuffer. Interrupts disabled across the window.
4. Warm the routine in the I-cache by calling it twice in a dry-run mode (EBUS bit never set, same instruction path) right
   before the real call; the real call must not miss in the I-cache.
5. Window shape: write MI_MODE set-EBUS (0x400), read MI_MODE back (sync, keep bit 8 in a register), do the case's few uncached
   accesses into registers, write MI_MODE clear-EBUS (0x200), read back again; return registers through a0-pointer stores done
   **after** EBUS is off. Many tiny windows, never one long one; print one USB line after each window so a hang shows where.
6. Order cases from least to most risky: (0) EBUS on/off toggle with no RDRAM access + readbacks; then A-P1 cases 1-4 from the
   note; the timing case 5 (1,024 EBUS `lw`, 1,024 `ld`, 1,024 `sw`; Count before/after, XOR-accumulate reads) last.
7. After the last case: EBUS off verified, VI left blank, normal bounded AUX poll + `T64EBUS,DONE` line.

## Output and verifier
Lines `T64EBUS,...` with START/META (MI_VERSION, MI_MODE at boot, `get_memory_size()`, build id, test buffer address)/per-case
(case id, repetition, written value, EBUS-read raw 32/64-bit values, post-EBUS normal readback of the data word, MI_MODE
readbacks, ticks)/END with CRC over all lines like the geometry probe. Strict verifier
`benchmarks/n64/ebus_probe/verify_capture.py` + tests (synthetic pass log, missing window line = hang location reported,
EBUS-bit readback not set = case invalid) that also scores predictions (a)-(g) from the note into a JSON summary (HIT/MISS per
item, with the decision-rule result).

## Deliverables
- ROM built into `/Volumes/NVM/Tensor64-Private/working/ebus_ap1_v1/build/` (sha256 via `zhash`); host tests pass;
  `objdump` excerpt of each window routine in the receipt showing no stack/cached access and its alignment/size.
- Receipt `docs/research_notes/2026-10-20_ebus_ap1_build_receipt_v1.md`: hash, case list, safety checklist 1-7 with evidence,
  exact HIL command for me, source locators, deviations.
- Do not edit `crash_recovery.c`, `sc64aux.c` or anything under `benchmarks/n64/hang_recovery_probe/` (another worker owns them).
  Commit only your files with `git commit -m "..." -- <paths>` (shared checkout; never `git add -A`). Push to main is fine.
- Final summary starts with "Needs you: nothing" or the blocker; list commits and the ROM hash.
