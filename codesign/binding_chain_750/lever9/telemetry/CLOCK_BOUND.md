# Conditional CP0 bound: offline only

`modular32.check` and `check_summary` are arithmetic primitives, not evidence
validators or certificates. Under the *independently established* assumptions
of one continuous non-resetting Count, a complete ordered sample sequence and
an independent whole-scope host bracket and frequency ceiling, S is the sum of
unsigned 32-bit differences and elapsed is S+k*2^32. The checker requires
S <= ceil((duration_ns+uncertainty_ns)*frequency_num/(10^9*frequency_den))
< S+2^32. The upper edge is strict; ceiling is intentionally conservative.
Integers only; Python arithmetic cannot overflow. The summary interface checks
32-bit endpoints/count, 64-bit sum, modular consistency and maximum possible
sum. It cannot detect a reset, reordered-but-congruent samples, omitted samples,
misattributed writers, fabricated brackets or an uncertified frequency. Even a
successful result explicitly says chronology and physical provenance unverified.
No caller may treat it as authorization, physical measurement, service time,
partition causality, or schedule improvement. No frequency value, artifact hash,
user assertion or fit is made into a trusted certificate by this module.
`experimental_log.decode(require_chronology=True)` remains unconditionally
rejecting; the current anchors alone are NOT whole-run samples.

## Concrete integration dependencies

* The retained pass8 A stamp staged `main.c`, `run_case`, samples only
  positions 127..254 at the `for (unsigned pos=0; pos<255; ++pos)` entry;
  its `l9_data` and anchors reset per `run_case`, and the L9 dump is per rep
  after `sustained_finish_quiesce`. The parent `main` iterates
  `T64_X5V6_REPS` and `N_CASES`, with setup and `wait_ms(5000)` before it.
  Therefore measuring only 128 anchors or receiving the first debug record
  after boot cannot bound prefill, prior reps or an earlier guest start.
* Proposed staged-only hook: one main-writer fixed-size cumulative state,
  initialized exactly once before the rep/case loop; sample raw Count at
  loop entry for all 255 positions including prefill, and at case entry/exit
  plus first/last relevant boundaries around the entire loop; never reset per
  rep. Record first/last raw32, checked uint64 modular sum, checked uint32
  count, overflow/error flags, build/run/scope and rep/case counts; dump only
  after final quiescence. Account for failures and missing terminal framing by
  rejection. Instrument both null and stamp with matching reads, branches,
  writes and storage, while null exports no usable timing. Audit all other
  warmup/token loops in the exact staged input, and prove every event being
  qualified lies inside first/last sample; if not, extend the hooks. Protect
  writer ordering and compiler visibility, audit IRQ interaction and reset
  paths; do not merge ISR and main streams by timestamp alone. Rebuild both
  modes and arms, rerun I-cache and `project_memory.py`; current B 8324336
  and margin 32892 are projections, not a physical memory bound.
* Host hook must bracket the *actual* decoder upload/boot, starting before
  `subprocess.run(upload_args+[str(rom)])` in
  `benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py`, ending
  after `wait_for_guest_save` returns successful terminal evidence. Existing
  debug reception starts after upload and its timeout clock does not bracket
  boot. Preserve session/PI ownership and don't issue AUX/USB calibration in
  flight. Bind monotonic clock identity/resolution/uncertainty, terminal frame,
  capture, ROM, build receipt/manifest, actual helper/deployer bytes, run ID,
  setup identity, and independent frequency-upper-bound source and uncertainty.
  Validate actual hashes and identities, complete framing and no reset; reject
  missing/mismatched artifacts, scope or provenance. A free-form `trusted`
  flag or nominal clock/calibration fit is not that evidence. A wrapper around
  just the debug reader cannot establish this bracket. The current helper has
  no such auditable bracket artifact; modifying shared runner is out of scope.
* No integration path may assert complete chronology until cross-partition
  causality and event coverage are independently proven. A conditional bound
  alone only addresses missed wraps for its own ordered sequence and scope.

## Pinned library audit

Pass8 receipt pins `/Users/tech/.local/share/n64-toolchain/mips64-elf/lib/libdragon.a`
SHA-256 `a196bc9be620b6f15ca3719139908e2f077820e73929a76bf74da93ac4e4cb0b`.
`mips64-elf-objdump -dr` on that archive's `get_ticks` shows calls to
`disable_interrupts`/`enable_interrupts`, a CP0 Count read, unsigned 32-bit
subtraction of the low word of `ticks64_base`, and 64-bit addition/store.
The same archive's disable/enable implementation uses interrupt depth and
restores the prior IE bit; initialization and correct nesting are required.
The locally retained libdragon trunk `e356bf3f56f7` `src/n64sys.c:190-198`
and `src/interrupt.c:726-770` show matching source-level structure, but the
archive hash alone does not prove this snapshot produced that binary. Interrupt
masking serializes the software update only within its valid initialized/nested
contract; it cannot recover an unobserved complete wrap, prove no reset, or
order independent partitions. Installed `include/n64sys.h` describes Count and
nominal frequency; this is not an independently certified physical maximum.
No private source or generated binary is committed here.

Blocker: no independently justified setup-specific Count upper frequency,
whole-run ordered heartbeat artifact, or boot-to-terminal bound artifact is
available; no physical capture is authorized. Implement and verify those
exact hooks before accepting evidence. Nothing here executes physical commands.
