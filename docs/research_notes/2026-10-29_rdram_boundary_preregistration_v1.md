# RDRAM alignment/boundary and PI CRC matrix

Status: **HOST preparation / exploratory preregistration**, 2026-10-29. No physical
run of this suite has occurred. This extends SCO-80 plan revision 11. Prior
33/152/323-case captures and their failed attempts remain separate evidence.

## Question and scope

Does transfer start placement change CPU/cache or cartridge-to-RDRAM service
cost enough to affect tensor packing? Separate N64 RDRAM destination placement
from cartridge source placement. This suite measures isolated paths, with VI
explicitly disabled before all timing and the boot PI tuple left unchanged.
It does not measure PI/SP/RSP overlap or write RDRAM/RI timing fields. Those
follow after this matrix; it does not restart the historical geometry suite.

The opt-in `boundary` suite has 1,089 cases, seven windows each:

| Path | Matrix | Cases |
| --- | --- | ---: |
| Uncached word loads, doubleword loads, word stores; cached line fills | 45 starts × 5 sizes × 4 paths | 900 |
| Raw PI cartridge→RDRAM | 3 destination selectors × 9 sizes × 7 placements | 189 |

CPU spans are 1/4/16/64/256 KiB. Each selector has line-relative starts +0/+8/+16,
2 KiB-edge starts −16/0/+16, and its 1 MiB bit-boundary starts −16/0/+16.
Three internal 2 MiB selector boundaries have starts −16/0/+16. `0x800` and
2 KiB identify the same address interval here, so they share cases rather than
being counted twice. The labels describe tested address bits; they do not prove
installed chip geometry. +16 is another aligned cache line, while +8 tests a
half-line starting position without violating doubleword alignment.

PI lengths are 16/64/256 bytes and 1/2/4/16/64/256 KiB. Each length/selector has
one aligned arm; three source-edge arms (0x800−16/0/+16 relative to a final-ROM
64 KiB-aligned source); and three destination-edge arms with source fixed at
that aligned source. Source and destination edge factors are never combined in
one arm. Destination selectors 1/2/3 avoid the low runtime/heap island.

## Hypotheses, comparisons, and uncertainty

The measured transfer-size curves suggest approximately linear uncached costs
at large sizes. A single boundary-crossing cost should therefore shrink as a
fraction of a longer transfer. Prior paired-access measurements suggest a
2 KiB transition cost, but a sequential stream need not show the same penalty.
A flat placement curve is plausible; no selector ranking or absolute gain is
predicted. PI setup amortization should increase nominal MB/s with size, while
independent source and destination boundary effects may be small or unresolved.

Use same-path/same-size +0 controls within each CPU address family. Compare
PI edge triplets within the same length, destination selector, and changed side;
use the aligned arm as context, not as an exact mechanism-matched subtraction.
The manifest records addresses, lengths, changed axis, offset, and CPU control
case. Report raw windows, median and descriptive p10/p90, and matched median
ratios. There is no loop-control subtraction in this suite. Treat a consistent
>5% placement separation as a follow-up candidate, not a confirmatory threshold;
retain smaller effects and null results without converting them into bounds.

A fixed xorshift shuffle uses seed `0x20261029 ^ 0xB0A0DA7A`; seven repetitions
remain consecutive within a case, so this does not remove drift within a case
or between control/candidate cases. Future confirmation should interleave paired
windows and repeat the complete shuffled matrix with independently chosen order.
Seven windows do not estimate a robust p95. Raw 32-bit CP0 start/end/unsigned
delta are primary; 46.875 MHz conversions are explicitly `nominal_unverified`.
No external Count calibration is newly claimed.

## Integrity and stops

- All generated spans, including 16-byte guards, stay in `[0x80000,0x7e0000)`.
  Every case is checked before the first destructive write. Heap and stack
  guards are checked at boot; the heap is checked again after DFS/PI setup.
- Each store repetition poisons the span, then validates every written word
  against the deterministic sequence and checks both guards outside timing.
  This upgrades the earlier final-word-only integrity limit for this new suite;
  it does not retroactively upgrade the 323-case capture.
- Each PI repetition poisons its destination, checks both guards, and computes
  full-span CRC outside timing. Expected CRCs are derived from an untimed
  boot-timing reference read before any matrix writes. The strict host verifier
  independently generates the exact embedded payload and validates every
  requested offset/length against the observed CRC, even if guest flags say OK.
  The 384 KiB asset covers worst-case DFS alignment plus reference span.
- Cached line invalidation rounds to full 16-byte lines. Store/PI ownership
  transitions write back/invalidate CPU caches before uncached access. Guards,
  checks, state reads, and output are outside the measured regions.
- A 35-word readable/static state vector is compared after every case: six
  RDRAM registers (2/3/4/6/8/9) × four selectors; RI
  mode/config/select/refresh/latency/RERROR; four PI DOM1 fields; VI control.
  The later [SCO-188 masked-state addendum](2026-10-29_rdram_boundary_preregistration_sco188_addendum_v1.md)
  supersedes the earlier exact-compare description for the six documented
  MODE current-control bits and RI_REFRESH bit 16 only; every other bit remains
  exact. Moving REF_ROW, RI_CURRENT_LOAD, and write-only RI_WERROR are excluded.
- Each PI wait has a Count deadline; interrupt masking is released on timeout,
  PI is reset, and the guest emits a failed terminal record with case identity.
  A store/guard/state mismatch stops before the next case. All failures stay
  diagnostic/failed, with raw evidence preserved. Existing crash recovery is
  installed first in main and remains linked.
- The strict verifier requires all cases/order, endpoint arithmetic, full PI
  checks/count, matching state snapshots, VI off, boot PI equality, and capture
  CRC. The normal physical runner additionally binds exact ROM/readback,
  source/case hashes, device identity and immutable raw capture.

The shared locked session manager remains mandatory. Recheck actual ownership
and stock/park state before acquisition, and verify which bounded teardown
branch completes. No firmware changes, physical power cycling, training, corpus
scans, or spend are included. Never repeat a known-failed timing value.

## Sources and evidence class

- **Source-derived API contract:** corpus source ID `libdragon`, preview
  `39d0d6096130836a65710da6730290701d060272`, `include/dma.h` raw DMA alignment
  declarations and `include/n64sys.h` cache invalidation contract;
  `src/n64sys.c` cache-line implementation. Local notes:
  `/Volumes/NVM/n64-research/n64-reference/frameworks/libdragon/LIBDRAGON_TECHNICAL_INDEX.md`.
  Installed toolchain identity and compiled-source hashes belong in the build
  receipt; the corpus snapshot is not asserted to be the installed binary.
- **Source-derived hypothesis:** SC64 source `a1e7996d2cbece686820a5c785029c68514f17b0`
  source-row mapping described in corpus `SC64_TECHNICAL_INDEX.md`. Its 2 KiB
  cartridge SDRAM row is distinct from N64 RDRAM destination address handling.
- **Existing setup-specific physical evidence:**
  `2026-10-29_rdram_geometry_expansion_v1.md` and
  `2026-10-29_rdram_transfer_curve_expansion_v1.md`. Their Count conversions are
  nominal, store integrity limitations and first-attempt crash stay recorded,
  and exploratory throughput claims still require independent review.
- **Implementation contract reused:** corrected stock probe
  `benchmarks/n64/rdram_stock_timing_probe/main.c`, readable/static whitelist;
  no REF_ROW or RI_WERROR invariance is inferred.

No new hardware performance or model-quality conclusion follows from host
compilation or synthetic verifier tests.

## Reproduction and responsibilities

Host-only build (requires committed inputs for a physical-eligible receipt):

```sh
python3 scripts/build_rdram_geometry_probe_v1.py --suite boundary --output /Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_boundary_v1
python3 -m unittest discover -s benchmarks/n64/rdram_geometry_probe -p 'test_*.py'
python3 -m unittest discover -s benchmarks/n64/rdram_stock_timing_probe -p 'test_*.py'
```

`--allow-dirty` is a development-only build and cannot pass physical preflight.
The receipt pins the builder and verifier as well as guest, generator, payload,
Makefile, and recovery sources. The existing geometry suite remains the default;
its historical fixtures and metadata remain supported.

Tensor64 Lead owns integration, matrix prioritization, fixes, and reporting.
Tensor64 Runtime owns physical-runtime engineering and exclusive console-session
controls. Tensor64 Training owns data integrity; the leakage/disjointness HOLD
remains. Evidence Reviewer independently checks ROM/runner/verifier and the
classification of exploratory reports, without operating the console. Routine
execution stays with the lead; CEO only for concrete escalations. Diffusion stays
parked.

Next: independent code/evidence review; resolve substantive findings, then run
the pinned matrix through the existing locked runner when the console is actually
available. Preserve failed/corrected records. Continue into CPU/RSP/SP overlap
and matched VI arms afterward; no arbitrary experiment-count cap applies.

## Prepared host candidate

- Committed implementation: `70a47c9fb77b7d56079e4ce630475bf56272449b`.
- Clean build ID: `70a47c9fb-d90454104e3b-boundary`, 1,089 cases.
- ROM: 671,744 bytes, SHA-256
  `02f131296fd7ec2c11bbee1188a3c43765383387a268d38cd648c550cc55a2c9`.
- Source inventory SHA-256:
  `d90454104e3ba598f67db2ec7e13fb78e01916eb5f19ccacc3b29595919b1293`.
- Toolchain: `mips64-elf-gcc (GCC) 16.2.0`; SDK file hashes are in
  `build_receipt.json`. The final compile has no warnings. ELF size reports
  209,212 text / 4,256 data / 197,108 BSS bytes; runtime heap/stack guards still
  decide whether execution may start.
- Host tests: 20 geometry/verifier tests and 42 stock/runner tests pass. Both
  opt-in boundary and legacy 323-case modes compile. The preflight tests now
  use a disposable committed fixture; they no longer require a dated private
  build to match forever-changing source bytes.
- Host-only `validate_geometry_build_receipt` accepts the clean candidate,
  source inventory, case-list hash, ROM identity, and private output namespace.
  This validation does not acquire the console, identify hardware, or establish
  physical correctness. No emulator execution or physical run occurred.

Artifacts are addressed under
`/Volumes/NVM/Tensor64-Private/working/rdram_probe_v1/build_20261029_boundary_v1/`.
The existing private-root symlink currently resolves to
`/Volumes/Vault/Agentic/Tensor64`; the validator uses that resolved namespace.
This differs from the repository instruction calling for a physical NVM private
root. Historical assets and that shared symlink were not moved or changed.
Runtime engineering must reconcile the storage-location conflict before new
physical capture writes; the successful host preflight is not proof of NVM
residency. Earlier development builds remain labelled dirty or incomplete and
are not physical candidates.
