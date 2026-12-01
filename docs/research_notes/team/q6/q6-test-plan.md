# Q6 test plan — Studio-only first, physical last

VERIFIED-AT: 2026-12-01T05:03Z on the Mac Studio. Repo HEAD `93c535243`.
Provenance: assembled by `tensor64-lead` from `q6-analysis.md` §5/§8 in this
same directory. The q6 lane wrote the analysis and then its session timed out
before writing this companion; no new measurement is claimed here. Tests marked
**already run** were executed on this Studio by the lane (outputs quoted in
`q6-analysis.md` §1 and §5).

Boundary: no Mac Pro, no physical console, no `/Volumes/NVM`, no GPU, no Ares.
Commands assume cwd `repo/`. "PHYS" = needs the N64 + SummerCart64 console,
which is on the Mac Pro and off limits (rule 0), so PHYS tests are ordered but
not executable from this Studio.

Ordering rule: information per unit effort. Static host checks that can kill a
hypothesis outright come first (T1–T6); fixture builds that need the absent N64
toolchain next (T7–T8); physical runs last (P1–P4).

## Studio-only tests

| # | Hyp. | Single discriminating test | Exact command (cwd `repo/`) | Pass / expected | Effort | Status |
|---|---|---|---|---|---|---|
| T1 | H1 | Linked activation-address check on the exact failing ELF vs the rebuilt overlay. Binary: pre-fix reports `0x000 != 0x220`; current passes 120/120. | `python3 benchmarks/n64/rsp_multipos_i4_probe/test_q6_activation_address.py --rsp-elf benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_trace.elf` then `... --rsp-elf benchmarks/n64/rsp_multipos_i4_probe/obj_q6/rsp_multipos_q6.elf` | FAIL `0x000 != 0x220` (pre-fix), PASS 120/120 (overlay) | S | **already run** — both outcomes as expected |
| T2 | H2 | Hash the committed 212,992-byte trace ROM against the pinned contract hash; a match to `19395aa3` proves it is pre-fix and cannot test the fix. | `shasum -a 256 benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_value_trace.z64` | `19395aa3…` = pre-fix confound confirmed | S | **already run** — matches pinned hash |
| T3 | H6 | Host round-trip of the low/high output-plane split plus static address audit; a decode bug would make every A/S row wrong while N stays zero. | `make -C benchmarks/n64/rsp_multipos_i4_probe -f Makefile.q6 host-check` (runs `test_q6_contract` 1,920 rows, `test_q6_output_hashes`, decode checks) | all host tests PASS | S | **already run** — PASS |
| T4 | H3 | Replay a 128-SAMPLE log through the `record_sample()` accept/reject model; exactly 104 accepted + 24 rejected at M=2/4/8 confirms bookkeeping, not lost commands. | `python3 benchmarks/n64/rsp_multipos_i4_probe/test_analyze_q6_log.py` | `accepted=104 rejected=24 sample_lines=128` | S | **already run** — exact arithmetic reproduced |
| T5 | H7 | Source VU dependency-spacing check (`vsar`→`vaddc`→`sqv`, `mtc2`→multiply). A spacing bug here would be visible statically; runtime proof still needs PHYS. | `python3 benchmarks/n64/rsp_multipos_i4_probe/test_q6_rsp_vu_hazards.py` | PASS on source spacing | S | **already run** — PASS |
| T6 | H8 | DMEM extent assertion from the linked layout: `MP_STATE + 0xDA0 + 0x20 <= 0x1000`, and max-M DMA extents inside their reserved ranges. | `python3 -c "print(0x220+0xda0+0x20 <= 0x1000)"` plus `grep -E 'rom_dmem|\\.data' benchmarks/n64/rsp_multipos_i4_probe/obj_q6/rsp_multipos_q6.map` | `True`; headroom `0x20` (boundary, latent risk) | S | **already run** — fits with 32 B headroom |
| T7 | H4 | Build a fixture whose packed weight nibbles are all `8` (centered zero) with nonzero activations: correct unpack/dot must give exactly 0 at every M; any nonzero row isolates the unpack/dot path. | Fixture generation under `benchmarks/n64/rsp_multipos_i4_probe/`, expected values from the `test_q6_contract` host oracle; rebuild needs the N64 toolchain | host expectation = all-zero rows; ROM run = PHYS | M | not run (toolchain absent) |
| T8 | H5 | Build a fixture where every 64-column activation group sums to zero with `scale=512`: correction is exactly zero and scale identity, so output must equal the raw dot. | Same fixture harness as T7; host oracle for expected dots | host expectation computed; ROM run = PHYS | M | not run (toolchain absent) |
| T9 | H1/H2 | Full rebuild gate after any source change: host checks + startup entry point + address check + ROM image. | `make -C benchmarks/n64/rsp_multipos_i4_probe -f Makefile.q6 candidate-check` | all targets PASS | M | blocked: toolchain path `/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain` absent on this Studio |

Notes: `host-check` also runs `test_q6_boot_stages.py`,
`test_runner_capture_binding.py`, `test_q6_candidate_contract.py`,
`test_verify_q6_capture.py`, `test_verify_q6_calibration.py`,
`test_run_console_guard.py` and `codesign/event_sim/test_q6_event_dag_v1.py`;
all passed in the lane's run. `candidate-check` adds `all`, `startup-check` and
`address-check`.

## Physical tests (ordered, blocked by rule 0)

| # | Hyp. | Test | Pass condition | Effort | Status |
|---|---|---|---|---|---|
| P1 | H1 | Boot the post-fix candidate `f901620c` and count errors. Already observed twice (`RESULT.md:29-32`) but UNCLEAN/no independent review. | 128/128 samples twice, `DONE ok=1`, oracle-matching hashes | S (one console session) | blocked: console on Mac Pro |
| P2 | H1/H2 | Control run of the committed pre-fix trace `19395aa3` **vs** a trace rebuilt at current source (expected `ecfc6b50`). Prevents reading the old binary as "the fix failed". | rebuilt trace matches oracle; pre-fix trace reproduces the old wrong-dot signature | M | blocked: toolchain + console |
| P3 | H4/H5 | Execute the T7 all-8 fixture and the T8 sums-zero fixture on the RSP. | T7 all-zero A/S rows; T8 output equals raw dot | M | blocked: console |
| P4 | H7 | Double every documented VU gap (or 8 nops before each VU read/store) in the same M=1 build. | errors/hashes unchanged → H7 killed; changed → hazard confirmed | M | blocked: console |

P1 carries the most information for the least effort and should go first when
the console is available; P2 is the guard against the known trace confound.

## What this plan does not cover

- No M=4/8 or N DMEM trace exists; forensic arithmetic covers fixture 0, M=1/2,
  A/S only (`analyze_q6_dmem_failure.py:161`).
- No emulator path: `ls /Applications | grep -i ares` exits 1 on this Studio.
- No Tick registration or clean-data claim; `RESULT.md:3` keeps the candidate
  `NOT YET REGISTERABLE`.
