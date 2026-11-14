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
* `--telemetry-heartbeat` opts in to a staged-only single-main-writer fixed
  summary. It samples raw Count once after crash-handler installation, around
  startup `wait_ms(5000)`, at each case boundary, at entry to each of the 255
  prefill/decode positions in every rep, and once just before terminal output.
  Cumulative state is never reset per rep; checked count, sum, token/case counts
  and bad flags catch overflow, unexpected coverage or non-quiescent chain.
  The terminal USB `L9HB` carries build ID/arm/mode and first/last/sum/count;
  null and stamp do identical sampling/state updates, with timing values masked
  to zero at output for null. Failed runs do not emit the success summary.
  A headerless raw Count summary is conditional only: it cannot detect resets,
  a hidden wrap, cross-writer order or authorize a physical result. In
  particular these raw samples do not update libdragon's software highword.
  `heartbeat_log.py` checks summary identity and scope against explicit caller
  expectations; its separately provided SRAM terminal and USB summary are not
  an authenticated binding or cross-stream ordering proof. Missing or malformed
  identity/scope/terminal/overflow rejects; `require_chronology` still rejects.
  Any alternate transformed source must pass exact-anchor matching and have
  all other token/warmup loops audited before claiming equivalent coverage.
* For the staged X5 v6 heartbeat builds described below, the host hook must
  bracket the *actual* decoder upload/boot in
  `scripts/run_heldout_x5_v6_physical.py`: start before its decoder upload
  `subprocess.run(...)` and end after `wait_for_guest_save` returns successful
  terminal evidence. The earlier reference to the G3 sustained runner was
  incorrect for these builds: their manifest schema is
  `tensor64-x5v6-build-v1`, and the X5 runner's `validate_build` accepts the
  retained A-stamp build. The G3 runner is a different workflow; its hook
  would not instrument this X5 session. Any alternate runner needs its own
  verified before-upload through terminal boundary. Existing
  debug reception starts after upload and its timeout clock does not bracket
  boot. Preserve session/PI ownership and don't issue AUX/USB calibration in
  flight. Bind monotonic clock identity/resolution/uncertainty, terminal frame,
  capture, ROM, build receipt/manifest, actual helper/deployer bytes, run ID,
  setup identity, and independent frequency-upper-bound source and uncertainty.
  Validate actual hashes and identities, complete framing and no reset; reject
  missing/mismatched artifacts, scope or provenance. A free-form `trusted`
  flag or nominal clock/calibration fit is not that evidence. A wrapper around
  just the debug reader cannot establish this bracket. The X5 runner now has
  an opt-in `--record-host-bracket` raw observation: monotonic timestamps
  surround upload through the successful terminal reader, and the output
  records the terminal, USB log digest, clock description, and before/after
  ROM, manifest, runner, deployer and terminal-reader hashes. It is explicitly
  unqualified, including when the following SRAM capture fails. Matching input
  snapshots do not prove the input bytes stayed unchanged between snapshots. It does not
  establish host suspend continuity or clock uncertainty, full helper identity,
  capture binding, setup identity, a frequency ceiling, or absence of guest
  resets. A consumer must not treat the observation as a bound certificate.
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
physical whole-run heartbeat capture, or boot-to-terminal bound artifact is
available; no physical capture is authorized. Implement and verify those
exact hooks before accepting evidence. Nothing here executes physical commands.

## Offline staged build check

Exact recovered A/B source fixtures under `/Volumes/NVM/Tensor64-Private/working/b-7bk-19-2-recovered-fixtures-20261113` were transformed in the unit tests. Four opt-in instrumented ROMs were independently rebuilt offline from the same private input arguments pinned in the pass8 receipts, not executed, under `/Volumes/NVM/AI_Agent_Runtime/tmp/t64-clock-proof-build/artifacts/{A,B}-{null,stamp}`. Each receipt pins source, input assets, toolchain, random build identity and ROM; `verify_build.py` passed all four and the existing I-cache check reported no overlap. A private offline adapter (`/Volumes/NVM/AI_Agent_Runtime/tmp/t64-clock-proof-build/offline_builder.py`, SHA-256 `0fa31737b836319152ff2cdb0ca928161225ad80a1f21dddd0493f3513ae68b6`) narrowly overrides only the two output-root containment checks for the explicit NVM private scratch root; it does not modify the shared builder or its runtime source. Build logs and verification/projection JSONL are beside it. The adapter and artifacts are private, not required for normal builds or committed as assets.

Build ROM SHA-256: A-null `96b843f3e7bd400a0c9ce140430e649b2e343862ba2d65740021f1d0e07afc8c`; A-stamp `3da809c8f338727f8a616725b47d061453e3ad9f36e2b11114143353c950e3ac`; B-null `f24be7ce93b71554ac03b1ad8eee14a24ae2b61f9c512bed78a93ca657d554cb`; B-stamp `8e374008ae77d308e6b4044b1493b339ee95303fe594a2678909f20a46d0a9c2`. For both arms, null/stamp `l9_hb_sample` machine instruction bytes matched (44 instructions); source-transform tests also compare normalized modes. This checks the sampler, not identical full-program timings. Fresh linked projection A 7634880, B 8324528, B hard margin 32700 bytes in both modes: historical-based estimates only, not physical bounds or highwater measurements.
