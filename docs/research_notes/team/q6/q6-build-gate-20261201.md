# Q6 build gate — T9 / T7 / T8 on mac.local

VERIFIED-AT: 2026-12-01T19:19Z on `mac.local` (Mac Pro), build-only.
Repo HEAD `f92759cc2`. Operator: `tensor64-max` (executor seat under t64-lead).
Toolchain: `/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain`.
Build tree: `~/T64-build/20261201/` — an `rsync -a` copy of
`repo/benchmarks/n64/` plus `repo/codesign/event_sim/`, **not** a git clone
(owner rule: light git only on the Studio). All builds ran `nice -n 10`.
No SC64, no `sc64deployer`, no console access was used.

Test definitions: `docs/research_notes/team/q6/q6-test-plan.md` (T7, T8, T9).

## T9 — full rebuild gate

Exact command from the test plan (cwd `repo/`):

```
make -C benchmarks/n64/rsp_multipos_i4_probe -f Makefile.q6 candidate-check
```

Executed on mac.local as:

```
export N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain
export PATH=$N64_INST/bin:$PATH
cd ~/T64-build/20261201
nice -n 10 make -C benchmarks/n64/rsp_multipos_i4_probe -f Makefile.q6 candidate-check
```

Result: **RC=2**, because `host-check` stops at `test_verify_q6_calibration.py`
(see FAIL-STALE-PIN below). Every other target was then run individually so
the gate is complete. Per-target results:

| # | Target | Result | Evidence |
|---|---|---|---|
| 1 | `test_q6_mailbox_wire` | **PASS** | `PASS Q6 T64MBOX1 v2: fresh generation, bound addresses, checksum and explicit failure` |
| 2 | `test_q6_contract` | **PASS** | 3 PASS lines incl. `q6 oracle == production CPU GEMV: 1920 row comparisons across M=1/2/4/8` and int32-overflow rejection |
| 3 | `test_q6_boot_stages.py` | **PASS** | `Ran 3 tests … OK` |
| 4 | `test_runner_capture_binding.py` | **PASS** | `Ran 3 tests … OK` |
| 5 | `test_q6_candidate_contract.py` | **PASS** | `PASS q6 candidate schedule contract: A/S/N bytes and transfer counts for M=1/2/4/8` |
| 6 | `test_q6_rsp_vu_hazards.py` | **PASS** | `PASS q6 RSP vector-unit dependency spacing` |
| 7 | `test_q6_output_hashes.py` | **PASS** | `Ran 1 test … OK` |
| 8 | `test_analyze_q6_log.py` | **PASS** | `Ran 8 tests … OK` |
| 9 | `test_verify_q6_capture.py` | **PASS** | `Ran 11 tests … OK` |
| 10 | `test_verify_q6_calibration.py` | **FAIL-STALE-PIN** | `Ran 6 tests … FAILED (errors=6)`; every error is `git show 0fbef07e1…` → exit 128 |
| 11 | `test_run_console_guard.py` | **PASS** | `PASS multiposition direct runner rejects physical execution before any guard/session import` |
| 12 | `codesign/event_sim/test_q6_event_dag_v1.py` | **PASS** | `Ran 3 tests … OK` (needs `PYTHONPATH=~/T64-build/20261201`) |
| 13 | `all` (ROM image) | **PASS** | `rsp_multipos_q6_candidate.z64`, 327,680 B, SHA-256 `94cf9cc38164b7aae30eea14bc1d2fe2aec1ac43ae6cd26356f9d0677292232a` |
| 14 | `startup-check` | **PASS** | entry `0x80000400`, `80000400 T t64_stack_entry` |
| 15 | `address-check` | **PASS** | `PASS HOST rsp_multipos_q6.elf: 120 linked A/S activation-address checks, M=1/2/4/8` |

**T9 verdict: PASS except `test_verify_q6_calibration.py`, which is
FAIL-STALE-PIN (pre-existing, not a build defect).**

### FAIL-STALE-PIN detail

`test_verify_q6_calibration.py:16` pins
`SOURCE_COMMIT = 0fbef07e1ce7290d5c1d7c7451b8d0489caa3623` (pinned by
`c0d3db991`, 2026-10-28). Its `setUp` runs
`git -C <project> show 0fbef07e1…:benchmarks/n64/rsp_dma_hide_probe/Makefile`
and the object is absent from the repository:

```
fatal: bad object 0fbef07e1ce7290d5c1d7c7451b8d0489caa3623
subprocess.CalledProcessError: Command ['git', '-C', '/Users/tech/T64-build/20261201',
  'show', '0fbef07e1ce7290d5c1d7c7451b8d0489caa3623:benchmarks/n64/rsp_dma_hide_probe/Makefile']
  returned non-zero exit status 128.
```

Per t64-lead (2026-12-01 redirect): the pin is stale and pre-existing; it is
not in `repo/`, not in `private/vault-catalog/history/public-main-commit-map.txt`,
and was not lost by the 2026-12-01 consolidation. Not hunted further (no
`git cat-file --batch-all-objects`/`fsck` on the Studio, no `.git` rsync, no
`private/` access). The test is recorded as FAIL-STALE-PIN and excluded from
the pass/fail judgement of the build.

## T7 / T8 — discriminating fixtures and probe ROM

Fixtures are built by `q6_probe_fixtures.h` (new, separate from
`t64mp_build_fixture()` so committed fixtures 0–3 and the P1 candidate
contract are untouched):

- **T7** — every packed weight nibble is `8` (centered zero), activations
  nonzero and varied. A correct unpack/dot is exactly 0 in every row at every
  M; any nonzero row isolates the unpack/dot path.
- **T8** — every 64-column activation group sums to zero, `scale=512`. The
  `-8*sum` correction is exactly zero and the scale is identity, so the output
  must equal the raw dot.

### Fixture generator (host)

```
cd ~/T64-build/20261201/benchmarks/n64/rsp_multipos_i4_probe
nice -n 10 make -f Makefile.q6 probe-fixtures
```

which is:

```
cc -std=c11 -O2 -Wall -Wextra -Werror -I. -I../kernels \
   gen_q6_probe_fixtures.c -o obj_q6/gen_q6_probe_fixtures
obj_q6/gen_q6_probe_fixtures
```

Output (RC=0):

```
T64MPQ,FIXTURE,name=t7,bytes=16704,nonzero_group_sums=64,nonzero_oracle_rows=0,file=obj_q6/q6_probe_t7.bin
T64MPQ,FIXTURE_CHECK,name=t7,t7_all_zero=1,t8_sums_zero=0
T64MPQ,EXPECT,name=t7,m=1,hash=a7b537c5,row0=0,row1=0,row2=0,row3=0
T64MPQ,EXPECT,name=t7,m=2,hash=e6a1d1c5
T64MPQ,EXPECT,name=t7,m=4,hash=4d7705c5
T64MPQ,EXPECT,name=t7,m=8,hash=1f116dc5
T64MPQ,FIXTURE,name=t8,bytes=16704,nonzero_group_sums=0,nonzero_oracle_rows=256,file=obj_q6/q6_probe_t8.bin
T64MPQ,FIXTURE_CHECK,name=t8,t7_all_zero=0,t8_sums_zero=1
T64MPQ,EXPECT,name=t8,m=1,hash=0fbea049,row0=-12284,row1=208,row2=-37756,row3=-1344
T64MPQ,EXPECT,name=t8,m=2,hash=31e28a35
T64MPQ,EXPECT,name=t8,m=4,hash=7fbf5f19
T64MPQ,EXPECT,name=t8,m=8,hash=ee1cbef9
```

Fixture binary layout (16,704 B each): codes 8,192 B, scales 64 B,
activations 8,192 B, group sums 256 B.

| File | SHA-256 |
|---|---|
| `obj_q6/q6_probe_t7.bin` | `7b4114a5910b33b6753264fc0081deaf653708b5a0d4caf83ccd0dd51211ff64` |
| `obj_q6/q6_probe_t8.bin` | `76b6baff35d35c4a2f8009de35359026facfb0e4467b6c7c381696379765eae1` |

Cross-check: the T7 expected hashes (`a7b537c5`, `e6a1d1c5`, `4d7705c5`,
`1f116dc5`) are identical to the `Q6ZERO,m=…` hashes printed by the existing
`test_q6_contract` zero-output helper, so the T7 oracle is not a new,
unreviewed computation.

### Probe ROM

```
nice -n 10 make -f Makefile.q6 probe
```

Result: `rsp_multipos_q6_probe.z64`, 327,680 B, entry `0x80000400`
(`80000400 T t64_stack_entry` verified with `mips64-elf-readelf`/`nm`).

| Artifact | SHA-256 |
|---|---|
| `rsp_multipos_q6_probe.z64` | `9fdb3842ce942463f8482f9515eb646a9a84630b9cd20a7adf129739216b1061` |

The ROM rebuilds the same fixture bytes from `q6_probe_fixtures.h`, prints
`T64MPQ,EXPECT` before each run, `T64MPQ,SAMPLE` per schedule (A and S) and
`T64MPQ,DONE,ok=…`, then `T64BENCH,SAVE_DMA_COMPLETE,DONE`. A physical P3
capture passes when every `SAMPLE` hash equals the matching `EXPECT` hash and
`DONE` reports `ok=1`; T7 additionally requires all-zero rows (the EXPECT
hashes above already encode that).

## P3 readiness

- ROM: `rsp_multipos_q6_probe.z64`, SHA-256 `9fdb3842…` (above).
- Expected values: the eight `T64MPQ,EXPECT` lines above (also printed by the
  ROM itself).
- Fixture bytes: the two `.bin` files with the SHA-256s above, for the runner's
  input attestation.
- Console status: still blocked on the boot failure between IPL3 ELF parse and
  `main()` (`docs/research_notes/2026-12-01_console_boot_diagnosis.md`,
  repo commit `548022c63`); needs hands at the console. P3 was not attempted.

## Caveats

- The build tree is an rsync copy, so `git show` cannot work there. This does
  not affect the calibration result: the pinned object is absent from the
  Studio repository itself (`fatal: bad object`), as t64-lead confirmed.
- The candidate ROM SHA-256 above is today's rebuild. It differs from the
  physical anchor pinned in `codesign/event_sim/q6_calibration_prediction_v1.json`
  (`c842454f…`) because the tree has moved since that capture (e.g.
  `t64_status_init` was added to all console ROMs in `d54bb7ba6`). P1 must
  either use this SHA or re-pin; it must not silently reuse the old anchor.
- `test_q6_event_dag_v1.py` needs `PYTHONPATH` pointing at the build root;
  without it the import of `codesign.event_sim` fails. This is a harness
  invocation detail, not a test failure.

## Files added/changed for this gate

- `benchmarks/n64/rsp_multipos_i4_probe/q6_probe_fixtures.h` (new)
- `benchmarks/n64/rsp_multipos_i4_probe/gen_q6_probe_fixtures.c` (new)
- `benchmarks/n64/rsp_multipos_i4_probe/main_q6_probe.c` (new)
- `benchmarks/n64/rsp_multipos_i4_probe/Makefile.q6` (adds `probe`,
  `probe-fixtures`)

## Reproduction (t64-lead takeover, 2026-12-01T23:30Z)

REPRODUCED: gate source commit `fae78c79b` exported from the Studio repo via
`git archive` (piped over ssh) into a fresh `~/T64-build/q6-regate-20261201` on mac.local
(the original build tree `~/T64-build/20261201` was lost in the 2026-12-01T20:29Z
scratch-wipe incident), then `make -f Makefile.q6 all` re-run under `nice -n 10` with the
same toolchain. `rsp_multipos_q6_candidate.z64` is byte-identical: SHA-256
`94cf9cc38164b7aae30eea14bc1d2fe2aec1ac43ae6cd26356f9d0677292232a` — matches row 13 exactly.
