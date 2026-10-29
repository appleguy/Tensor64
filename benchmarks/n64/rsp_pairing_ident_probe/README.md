# HOST / SIM / ANALYTIC — RSP pairing identification, UNCLEAN

HOST: This directory builds a libdragon ROM that tests adjacent scalar-unit
(SU) and vector-unit (VU) issue, operand hazards, branches, register reuse,
and data-memory (DMEM) addresses on the Nintendo 64's signal processor (RSP).
All code executes from its 4 KiB instruction memory (IMEM). There is no
independent review. A host build is not an execution result or evidence of
physical timing, speed, fit, model quality, or clean data.

ANALYTIC: Read `preregistration.md` and `predictions.frozen.json` first. They
were committed at `99b7462097eee380e742be5002b8f56500f69ab2` before any ROM
execution. Never regenerate or overwrite them to accommodate a result. The
current simulator's conservative and directional pairing profiles are priors;
the frozen predictions identify unmodelled mechanisms and falsifying tests.

HOST: The deterministic generator produces 154 cases, seven shuffled repeats,
and independently shuffled adjacent case/null roles: 1,078 pairs and 2,156
raw samples. Each role uses the same setup and result dump. The null has an
all-NOP body of equal **retired dynamic instruction count**. This matters for
the repeated short loop: static body sizes differ, while both complete images
occupy 4,096 bytes. The tiny sequential interpreter in `oracle.py` computes
expected DMEM SHA-256 and FNV-1a32 values. The guest checks the latter over all
4,096 output bytes after each measurement. This oracle is our own limited
implementation, with zero-input reciprocal cases only, and is not independent
silicon validation.

## HOST build and checks

HOST: Use the existing Python environment; do not install packages. From this
directory:

```sh
PY=/Volumes/NVM/AI_Agent_Runtime/venvs/t64-predictor-fitter-20261026/bin/python
export PYTHONDONTWRITEBYTECODE=1
"$PY" write_build_receipt.py --check-freeze
N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain make host-test
N64_INST=/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain make -j2 PAIR_BUILD_ID=<unique-id>
```

HOST: Commit the owned implementation before creating its receipt. Use
`write_build_receipt.py --help` for the required source commit, build ID,
ROM, ELF, case-list, toolchain, build-log, exact build command and output path.
Receipt creation refuses dirty committed inputs, altered freeze/model bytes,
different linked RSP words, known timing-restoring helpers, ROM byte-order
mismatch, or missing linked code/data. It records compiler/library/tool hashes;
the installed libdragon source revision is unknown. ELF means the linked
Executable and Linkable Format file. ROM compression is disabled so allocated
ELF sections can be matched directly to ROM bytes.

## HOST record contract for the separate runner

HOST: No runner, upload, listener, console access, or lock operation is supplied
or executed by SCO-191. Another task owns the strict runner. The Tensor64 Lead
owns any later execution and required recovery. The ordinary Ares and physical
validation stages remain unperformed; this deliverable does not authorize them.

HOST: Runner inputs are the immutable ROM and receipt, generated case list,
committed preregistration and predictions, and pinned verifier source. Verify
the receipt's `source_commit`, `source_files_sha256`, `freeze_commit`,
`predictions_sha256`, `preregistration_sha256`, `case_list_sha256` (canonical
JSON), `case_list_file_sha256` (file bytes), `rom_sha256`, `elf_sha256`,
`toolchain_sha256`, `build_id` and `build_log_sha256`. The ROM embeds build ID
and canonical case-list digest. Preserve any failed attempt under a separate
identity; never repair a raw capture or silently substitute a ROM.

HOST: The guest emits `START`, `META`, 2,156 ordered `SAMPLE` rows, then:

```text
T64RSPPAIR,DONE,status=passed,pairs=1078,rows=2156,crc32=<8 lowercase hex>
```

HOST: `SAMPLE` preserves repetition/slot/case/role/order, retired count, raw
32-bit CP0 Count start/end, modular elapsed ticks, actual and expected DMEM
hash, SP status/PC, upload-readback result, completion marker and timeout.
CRC32 covers exact ASCII protocol lines through the final sample, including
LF newlines; it excludes DONE. Prefixes from a logging transport are allowed.
Missing/extra/reordered rows, failed correctness, wrong halt state or PC,
timeouts, changed metadata and CRC mismatches are rejected.

HOST: Collection buffers all rows. Logging, uploads and output hashing stay
outside Count brackets; interrupts are disabled during each start-to-HALT
bracket, and VI scanout is disabled. CPU upload/readback uses uncached SP
memory without SP DMA. No RDRAM, RI or PI timing register is requested by the
application. Local exception/assert handling reports failure and halts the RSP;
it does not install the shared recovery helper, which restores PI timings.
There is no automatic restart or cartridge AUX service. A future operator must
account for this failure behavior. Standard toolchain boot/library lineage
remains a residual, not a proven all-path register-access guarantee.

HOST: Offline verification, without console access:

```sh
"$PY" verify_capture.py --log <raw-log> --case-list build/case_list.json \
  --build-receipt build/build_receipt.json --output <new-json-path>
```

HOST: The verifier returns `HOST / UNBOUND`. Its checks cannot establish where
the log came from. The separate runner must bind exact ROM readback and private
raw capture hashes to the session, apparatus, versions, clock assumptions and
stop/recovery disposition before making any PHYS claim. Preserve every paired
delta, including negative deltas and Count wraps. The preregistered rejection
screen is a later analysis step; this verifier does not fit or score predictions.

## HOST / ANALYTIC residuals

HOST / ANALYTIC: UNCLEAN; no independent review or ROM execution; limited
sequential oracle and FNV32 collision risk; partial-lane, raw-field and divider
timing not fully modelled; whole-register/accumulator approximations; CPU
launch/poll noise and nominal clock conversion; no calibrated DMEM bank map or
DMA/RDRAM/PI contention; unknown installed library source revision; no physical
timing, quality, speed, fit or clean-data claim. No training, teacher scoring,
GPU work or lockbox data is involved. Q6 source and captures remain untouched.
