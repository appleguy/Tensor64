# Q6 integrated overlap probe — HOST handoff

HOST / UNCLEAN. The requested production-pilot build, strict offline verifier,
preregistration and nonexecuting console recipe are delivered. No console,
SC64 lock, upload, GPU, training, teacher scoring or emulator session was run.
There is no independent review. No speed, model quality, useful-token rate or
clean-data claim is made.

Probe-specific source is in `benchmarks/n64/q6_integrated_probe/` in the
canonical `/Volumes/NVM/AI_Coding_Projects/Tensor64` checkout. It references
shared stack-entry, crash-recovery and SC64 auxiliary helpers by hash in
`upstream_pins.json`; those inputs are included in the downloadable bundle. Other
lanes' dirty source and sessions were preserved. Work was committed on main;
nothing was pushed.

## Identity and commits

- Source and tests: `abd3dcea` — Build the Q6 cartridge overlap pilot and strict host verifier.
- Build/test/dry-run receipts: `f54389cf` — Record the reproducible Q6 overlap ROM build and dry run.
- ROM: `q6_integrated.z64`, 4,194,304 bytes.
- ROM SHA-256: `d1b9e06794cd0171505838e1d41e9f7b1088dee1cb728632166647effd6d79ad`.
- Build ID: `cf9b6ac6b9e771dd93c0c2801c41a41740fbf529d6a5f8853a3cbd1332b8060b`.
- Preregistration SHA-256: `3b68a40827aafd0e4d40b70b2695700c8065234b656a76ad88b18aeb70466bc2`.

The receipt pins the source tree bytes, installed compiler/libdragon/linker,
ROM, ELF, map, RSP object, RSP linked image and weight bank. Its source revision
contains the source commit above. The build identity follows these exact input
bytes, so unrelated later shared-main commits do not change the ROM identity.

## Delivered behavior

M=1/2/4/8, A/S schedules and q=1/16 row-block streams run N, serial, PI-only,
SP/RSP-only and concurrent controls. There are 32 original-fixture resident
admission cases followed by eight randomized repetitions of 80 cells, for 672
cases. Two 8 KiB RDRAM weight buffers alternate; the unmodified, hash-pinned Q6
kernel serializes its DMEM transfers and compute. Cartridge data is the ROM's
own 16 distinct weight banks. Scales remain resident in RDRAM.

Each computed block is compared elementwise with the scalar int64 oracle and
against the oracle hash table outside its timed interval. N and PI-only check
the zero-output oracle; final PI buffer occupants also get weight hashes. All
intermediate computed blocks retain distinct expected output hashes, exposing
stale-buffer reuse. Guard/timeout failures stop the matrix. No transport occurs
from admission through the last timing case. Complete raw timestamps, work
ledgers and validation results persist in a 581,128-byte record in the ROM's own
reserved writable capture interval, plus a generation-bound SRAM mailbox.

The verifier rejects malformed/truncated records, checksum changes, wrong case
order or work, wrong hashes, changed boot/end RI/Pak/PI readbacks, inconsistent
producer/consumer ordering, missing concurrent opportunity, stale session/token,
wrong mailbox, ROM readback mismatches and negative paired null subtraction.
It retains raw ticks and emits subtraction separately. Even a strict PASS has
`physical_acceptance=false`: this is a diagnostic pilot, not calibration.

## Validation performed

From the new probe directory:

```text
make host-check
Ran 19 tests in 12.561s
OK

make -B manifest
RSP: text 2184, data 4096, bss 0
VR4300: text 120920, data 31980, bss 790688
ROM_SHA256_BEFORE=d1b9e06794cd0171505838e1d41e9f7b1088dee1cb728632166647effd6d79ad
ROM_SHA256_AFTER=d1b9e06794cd0171505838e1d41e9f7b1088dee1cb728632166647effd6d79ad
BYTE_REPRODUCIBLE=True

python3 dry_run.py
HOST / UNCLEAN — DRY_RUN_ONLY=1; NO_SC64_ACCESS

python3 dry_run.py --execute
error: unrecognized arguments: --execute
EXPECTED_EXIT=2
```

The 19 tests include independent Python arithmetic for all 64 fixture/bank
combinations and four M hashes, original-golden compatibility, semantic mutation
tests with recomputed checksums, and complete synthetic receipt verification.
Synthetic test counters/state are HOST fixtures and provide no console timing
or hardware correctness evidence. Full output is in `HOST_TEST_OUTPUT.txt`,
`HOST_BUILD_OUTPUT.txt` and `HOST_DRY_RUN_OUTPUT.txt`. The build script checks
entrypoint `0x80000400`, BSS/heap headroom and ROM asset placement.

## Design, preregistration and recipe

- `DESIGN.md`: schedule, input/output ownership, memory maps, work ledger,
  instrumentation and acceptance limits.
- `preregistration.json` and `preregistration.sha256`: recorded before any
  capture or synthetic test fixture; predictions, interpretation and stopping rule.
- `CONSOLE_RECIPE.md`: Lead-only shared-lock upload with `--reboot`, UUID marker,
  quiet window, exact post-run ROM readback comparison outside the declared
  written payload, private raw capture, offline verification and park restore.
  It has not been executed. `dry_run.py` cannot access a device.
- `run_receipt.template.json`: required adapter beside the original live runner
  receipt, including lock/quiet/park provenance references.

The ANALYTIC model provisionally divides the one 64 KiB PI rung's 583,000 ticks
by eight, giving P=72,875 ticks per 8 KiB. This is an unvalidated size extrapolation,
not a measured 8 KiB rate. For complete consumer R and q blocks, serial is
`q(P+R)` and ideal pipeline time is `P+R+(q-1)max(P,R)`. Every M/q/A/S point and
full/partial/none/harmful interpretation is recorded in the preregistration.
Eight outer blocks are a fixed pilot; a fresh >=20-block confirmatory design
needs variance, declared multiplicity and endpoint uncertainty. There is no
significance/equivalence or architecture-speed claim here.

The preserved SCO-155 advice is report revision
`2de09663-6646-448f-9a9a-658dc00506ce`, body SHA-256
`faae3bcca1535216bb98bfbae8acdff11794f083b2bafac96131bdbe62c2b623`.
Its failure warning predates the newer PHYS diagnostic confirmation cited in
this task. SCO-113 was cancelled and had no report at the initial read; no Web
Pro answer was available to compare.

Source inspection also corrects a boundary ambiguity: upstream
`submit_candidate_commands` and the copied assembly already include SP input
and output DMA in first-write-through-wait ticks. Do not add those SP payloads
again to that prior. The newly added cost is cartridge PI arrival and the
declared CPU scheduler/observer. This is a HOST source finding, not new PHYS data.

## Residuals and exact remaining work

1. No EMU completion or PHYS run exists for this ROM. The installed Ares route
   uses Metal, and no safe CPU-only invocation was established under this task's
   no-GPU scope. The Lead must obtain authorized functional completion before
   a physical acquisition; a successful compiler run does not show RSP execution.
2. The Lead owns any console assignment, existing runner readback adapter,
   shared lock, ROM readback, private capture and stock/park restoration. This
   handoff grants no console access. Initiate nothing at/after 18:00Z.
3. All 45 raw state words require equality, including dynamic candidates.
   MODE/REF_ROW/RI_CURRENT_LOAD/RI_REFRESH can cause rejection of a healthy run.
   Resolve a documented comparator before making timing acceptance claims;
   never add a post-capture mask to obtain a PASS.
4. This is the production panel I0–I3 pilot. The advice's separate matched PI/SP
   train, DMEM-port and CPU-stress panels, 1 KiB/64 KiB reference sweep and denser
   observer contrasts remain follow-on experiments. Their coefficients are not
   measured or inferred by this build.
5. Consumer endpoints combine SP input, RSP compute and SP output. PI idle
   observed after the consumer is an upper bound on completion. No exact stall
   counters, standalone SP-output service or DMEM contention result is available.
6. Scales are resident; next-bank addresses are preknown; only finite synthetic
   fixtures are covered. The nominal Count clock is uncalibrated. No trained
   model, lockbox data, model-quality or useful-token result is involved.
7. UNCLEAN label retained; no data-cleanliness assertion, and no independent review.

## Skills loaded by hand

Before this continuation's technical review, I read
`/Volumes/NVM/n64-research/skills/MANUAL_LOADING.md`, the corpus `AGENTS.md`,
`README.md`, `n64-reference/RESEARCH_MAP.md`, `INDEX.md`, `COVERAGE.md`,
`UNANSWERED_QUESTIONS.md`, `skills/README.md`, the evidence/provenance rules,
and the ramp-up index. From the 56-package manual catalog, these 21 skill files
were read in full:

- Start-here: `n64-corpus-navigation`, `n64-platform-overview`,
  `n64-reference-research`, `n64-reference`, `n64-corpus-retrieval`.
- Tensor64 and build workflow: `tensor64-codesign`, `tensor64-build-ares`,
  `tensor64-branch-workflow`.
- PI/RDRAM/RSP and streaming: `n64-pi-dma-analysis`, `n64-rdram-and-ri`,
  `n64-cache-and-dma-coherency`, `n64-vr4300-cache-management`,
  `n64-rsp-and-sp-dma`, `n64-cartridge-streaming-engram`.
- Probe, evidence, and SDK: `n64-physical-measurement`, `n64-benchmark-rom`,
  `n64-test-rom-source-analysis`, `n64-summercart64`,
  `n64-libdragon-development`, `n64-rom-layout-and-assets`.
- The owner-approved `z-agent-tensor64-hil` guide was fetched and read through
  the required authenticated Paperclip skill-file API endpoint. It grants no
  console access; no lock was taken.

The remaining 35 catalog skills were skipped as outside this HOST handoff:
`t64-ml-research`, `t64-training-knowledge`, `tensor64-evidence`,
`tensor64-assets`, `tensor64-sc64-loop`, `tensor64-local-agent`,
`tensor64-bit-exact-decode`, `n64-rdram-floorplan-codesign`,
`n64-rsp-ternary-simd`, `n64-vr4300-core-analysis`,
`n64-expansion-pak-design`, `n64-flashcart-usb-debugging`,
`n64-flashcart-implementation-analysis`, `n64-boot-and-reset`,
`n64-ipl3-pif-cic`, `n64-emulator-source-analysis`,
`n64-service-manual-diagnostics`, `n64-sdk-toolchain-landscape`,
`n64-rom-format-identification`, `n64-assembler-encoding-analysis`,
`n64-menu-loader-development`, `n64-historical-development-systems`,
`n64-gameshark-loader`, `n64-gameshark-hardware-analysis`, `n64-64dd-tools`,
`n64-rdp-and-display-list`, `n64-rdp-color-combiner`, `n64-s2dex-microcode`,
`n64-tiny3d-development`, `n64-fast64-asset-authoring`,
`n64-video-interface-timing`, `n64-audio-asset-pipeline`,
`n64-joybus-accessories`, `n64-transfer-pak`, `n64-corpus-acquisition`.
The Paperclip task-document and generated-artifact instructions were also read
from the enabled `paperclip` skill. No selected skill path was unreadable.

The task-specific source-of-record instruction requires commits on `main` in
the shared canonical checkout; it takes precedence over the branch skill's
general isolated-worktree assumption. Only this task's report path is being
committed here. No console, emulator, GPU, training, or teacher-scoring work was
performed during this continuation.

## Plain-language summary for the Wiki Maintainer

Tensor64 now has a reproducible HOST build that can compare reading the next
weight block while the current block computes with doing those steps in order.
It checks every block's answer and keeps raw timing records. This prepares a
controlled console experiment; it does not show that overlap works on hardware
or that a language model reaches one token per second. File this summary in the
Tensor64 wiki with pointers to this issue report, the two implementation/receipt
commits, `DESIGN.md`, `preregistration.json`, `CONSOLE_RECIPE.md` and the build/test
receipts. The Lead owns the next functional gate and console run.
