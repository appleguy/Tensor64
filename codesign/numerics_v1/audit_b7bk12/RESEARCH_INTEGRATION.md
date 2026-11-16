# b-7bk.12 — numerics research integration

Folded from the stopped research lane `r-b-7bk12-numerics` (`RESULT.md` at pass 344;
source ledger `SOURCES.md`, S1–S497). Evidence snapshot 2026-11-16.

Status key: **ADOPTED** = admitted only within the stated scope; **REJECTED** = not
admitted for the claim it was offered for; **OPEN** = evidence absent or conflicting.
Evidence classes are kept separate: **P** physical console receipt, **E** emulator or
test implementation, **V** vendor report/specification, **M** manual/spec text,
**L** local source/build artifact. An emulator model or vendor screenshot never
closes a silicon claim.

Summary: **19 adopted / 15 rejected / 4 open**; open topics filed as
`b-7bk.12.3`–`b-7bk.12.6`.

## A. Physical console receipts (P)

| # | Topic | Finding | Status | One-line reason | Source ids |
|---|---|---|---|---|---|
| A1 | Per-op numerics | Fixed-ROM Q6 two-boot runs match the pinned host oracle 128/128 output hashes | ADOPTED | Bounded kernel-level correctness for one exact ROM/shape; not a per-op result. | S491, S494 |
| A2 | Per-op numerics | The 64-snapshot Q6 DMEM trace failed the first A case (40 errors; expected 40,836, actual 559,097) after omitting the relocated activation base | ADOPTED | Accepted as a failed acquisition; do not use it as a DMEM/address baseline. | S491 |
| A3 | Per-op numerics | Same Q6 diagnostic as a VSAR/VADD per-op or S230 saturation-bound receipt | REJECTED | Output hashes are kernel-level; no per-op inputs, results or ACC slices. | S230, S491, S494 |
| A4 | Dynamic mapping | Five repeatable `PhysicalAddr24` RDRAM bases across two boots: codes `02d230`, scales `02d1f0`, acts `0291f0`, metadata `028fb0`, outputs `027fb0` | ADOPTED | Bounded exact-ROM address snapshot matching the manifest/link-map. | S494, S495 |
| A5 | Dynamic mapping | Those bases as a bound event→operand/DMEM census | REJECTED | The checked-in prediction names another ROM/build tuple and is `NOT_REGISTERABLE`. | S495 |
| A6 | Memory peaks | New exact-G5L2 B1: 8,273,224 B RDRAM high-water, 6,724,144 B heap peak, 257 snapshots, 255/255 guards, ROM `2ca41645…`, ELF `f1d1685c…` | ADOPTED | Sampled fit for one artifact; 115,384 B below 8 MiB and 84,004 B below the 8,357,228-B policy limit. | S463–S466 |
| A7 | Memory peaks | That metric as continuous occupancy or actual stack high-water | REJECTED | It is a once-per-token aggregate plus a 64-KiB boundary canary, not instantaneous or stack measurement. | S464, S465 |
| A8 | Memory peaks | 14,144 B paint-instrumented stack depth as transferable to G5L2 | REJECTED | Different ROM (paint ROM hash `602252b1…`, not byte-identical). | S467 |
| A9 | Memory peaks | lever8 7,580,800-B sampled stamp high-water | ADOPTED | Distinct artifact from S463; keep the two peaks separate. | S42 |
| A10 | Tick prices | Current report: 69,775 catalog-priced, 19,910 conditional candidates, 2,152 unsupported, 9 omissions, `certified=false` | ADOPTED | Current status; inclusive walls still identify no exclusive service price. | S400 |
| A11 | Tick prices | New G5L2 capture logs 128 token totals, coarse SD/model/Engram/other buckets, 5,100 transfers and aggregate PI byte/wait/window totals | ADOPTED | Workload-level calibration only. | S463, S464 |
| A12 | Tick prices | Those aggregates as exclusive CPU/RSP/SP-DMA prices | REJECTED | Inclusive command walls cannot be decomposed; uninstrumented internals remain. | S463, S464 |
| A13 | Tick prices | lever8 has 32 sparse inclusive RSP K/V stamps (0.080011/0.086233 ms means at an operator-specified 62.5-MHz DP clock) and proves zero new exclusive prices | ADOPTED | Keep this artifact distinct from S463. | S42, S97, S156 |
| A14 | Tick prices | Q6 candidate contract marks the command/DMA schedule `NOT_REGISTERABLE` and lists unpriced CPU RSPQ, SP-DMA and compute primitives | ADOPTED | No valid event prediction exists for this schedule. | S495 |

## B. Emulator and test implementations (E)

| # | Topic | Finding | Status | One-line reason | Source ids |
|---|---|---|---|---|---|
| B1 | Per-op numerics | `nemu64-test` seeds ACC with one VMULF and reads VSAR encodings 0–14 from a fixed `vs` | REJECTED | The design cannot discriminate read versus write-back of the ACC slice; README is emulator-first. | S471, S473 |
| B2 | Per-op numerics | `nemu64-test` / `n64-systemtest` VADD vectors as silicon captures | REJECTED | Executable test definitions run in an emulator, not console output. | S468, S474 |
| B3 | Per-op numerics | `rsp_inval_instrs` and the nim.cx stress ROM as a valid-op numeric corpus | REJECTED | One tests invalid RSP instructions, the other CPU/cache/DMA faults, not vector arithmetic. | S126, S195, S492 |
| B4 | Dynamic mapping | Mupen64MCP / parallel-n64 as a physical Tensor64 trace | REJECTED | Emulator PI/task tracing and DMEM/IMEM reads; SP-DMA is emulated and has no dedicated history. | S460, S461 |
| B5 | Memory peaks | libdragon `sys_get_heap_stats` as high-water or stack telemetry | REJECTED | It returns current allocator use (`mallinfo().uordblks`), not a peak or stack value. | S496, S497 |
| B6 | Tick prices | hacktarux/systembench or Gopher64 as a raw price/validation receipt | REJECTED | Hard-coded expected RCP cycles and a semaphore poll; no raw dataset or per-op output. | S441–S443, S446–S449, S450 |

## C. Vendor reports and specifications (V)

| # | Topic | Finding | Status | One-line reason | Source ids |
|---|---|---|---|---|---|
| C1 | Per-op numerics | Retro Regen provenance correction: only v0.1.0 ran the Quick Test on original hardware; v0.1.7/v0.1.8 were emulator-checked | ADOPTED | Same-hash ZIP, README and ROM establish the version attribution; five console sessions are still vendor-reported. | S416 |
| C2 | Per-op numerics | Retro Regen/ModRetro aggregate RSP results as per-op silicon receipts | REJECTED | Aggregate screenshots/percentages only; modified source and raw original-console vectors are unpublished. | S416, S444, S451–S453 |
| C3 | Tick prices | HCS64's ~0.27 cycles/byte plus ~41-cycle DMA intercept as an adopted service price | REJECTED | Personal report with no code, raw receipt or device provenance; not Tensor64. | S417 |
| C4 | Tick prices | Nintendo UK/Japan 62.5-MHz RCP SP+DP specification as Tick calibration | ADOPTED | Corroborates the nominal rate; it does not calibrate the counter or resolve the conflict. | S488, S489 |

## D. Manual and specification text (M)

| # | Topic | Finding | Status | One-line reason | Source ids |
|---|---|---|---|---|---|
| D1 | Per-op numerics | SGI RSP guide p. 68 defines VSAR as reading the selected ACC slice to `vd` **and writing that same slice from `vs`** | ADOPTED | Primary manual wording; VSAR is a read-plus-write operation, not a read-only accumulator read. | S326 |
| D2 | Per-op numerics | The architecture chapter's “most VU computational instructions” wording as a VSAR read-only rule | REJECTED | That wording scopes a general VU category; it states no VSAR exception. | S326 |
| D3 | Dynamic mapping | SGI permits dynamic/generated data to be reserved in a compile-time global DMEM map | ADOPTED | Platform contract; not proof Tensor64 does so at runtime. | S326 |
| D4 | Dynamic mapping | Nintendo specifies a segment/base table, DMEM-only RSP access, 64-bit-aligned DMA and shared-engine constraints | ADOPTED | Platform constraints; not a Tensor64 runtime census. | S478 |
| D5 | Memory peaks | libdragon exposes total and current used heap only, with no peak or stack field | ADOPTED | Capability limit; no evidence establishes libdragon use in Tensor64. | S496, S497 |
| D6 | Tick prices | The RSP six-command DMEM output buffer can stall command emission, and FIFO microcode changes that buffering | ADOPTED | Admitted only as a scoped confounder; no source shows Tensor64 numeric kernels use that graphics-output path as a cost. | S478 |
| D7 | Tick prices | Clock facts conflict: SDK NTSC CLOCK 60.85 MHz, SGI RSP 62.5 MHz, Nintendo RCP spec 62.5 MHz, Nintendo draft 62.6 MHz | ADOPTED | Keep the 62.5-MHz Tick conversion operator-specified and provisional until a physical clock bridge. | S480, S326, S478, S488, S489 |
| D8 | Tick prices | SGI identifies RSP COP0 `$c12`/`CMD_CLOCK` as a read-only 24-bit RDP clock counter, CPU view `0x04100010` | ADOPTED | Counter identity is resolved at source level. | S326 |
| D9 | Tick prices | The local design note's “CP0 register 11” counter alias | REJECTED | `$11` is `DP_STATUS`; the clock alias is `$12`. | S326, S493 |

## E. Local source/build artifacts (L)

| # | Topic | Finding | Status | One-line reason | Source ids |
|---|---|---|---|---|---|
| E1 | Tick prices | Tensor64 reads symbolic `COP0_DP_CLOCK`; both installed `rsp.inc` copies (same SHA-256) map it to `$12` | ADOPTED | Local primary source corroborates SGI; `$11` is `COP0_DP_STATUS`. | S42, S44, S493 |

No retained Tick ELF/ROM disassembly or exact build receipt pins the included
`rsp.inc` header, so the artifact-level binding of that alias remains OPEN (folded
into item `b-7bk.12.6`).

## Open topics and new Beads items

| # | Topic | Open finding | Why it stays open | Source ids | Beads item |
|---|---|---|---|---|---|
| O1 | Per-op numerics | Physical ACC before/after semantics for VSAR with distinct `vs` patterns | Manual read+write wording is unverified on silicon; a recorder method exists but no captured corpus is published. | S326, S426–S429, S473 | b-7bk.12.3 |
| O2 | Dynamic mapping | Exact-build operation→operand/DMEM/DMA trace bound to a registered prediction | No per-callback/instruction counts; the checked-in tuple is not registerable. | S494, S495 | b-7bk.12.4 |
| O3 | Memory peaks | Continuous RDRAM occupancy and actual stack high-water on the exact G5L2 ROM | Current metric samples once per token and bounds a 64-KiB stack region rather than measuring it. | S463–S466 | b-7bk.12.5 |
| O4 | Tick prices | Exact-build boundary timings, exclusive CPU/RSP/SP-DMA prices and a raw RSP-DP24 clock bridge | Certification is false, no exclusive price exists, and the frequency conflict is unresolved. | S400, S495, S480, S326 | b-7bk.12.6 |

## Per-topic rollup

| Topic | Adopted | Rejected | Open | Decisive remaining gap |
|---|---:|---:|---:|---|
| Per-op numerics | 4 | 6 | 1 | Distinct-`vs` VSAR ACC receipt; S230 edge vectors. |
| Dynamic mapping | 3 | 2 | 1 | Exact-build trace tied to a registered event prediction. |
| Memory peaks | 3 | 3 | 1 | Continuous occupancy plus actual stack high-water. |
| Tick prices | 9 | 4 | 1 | Exclusive service prices plus raw clock calibration. |

## Status changes applied in this commit

- `TOPICS.md` preamble: Tick time conversion remains provisional at the
  operator-specified 62.5 MHz; counter alias corrected to `$c12`
  (`0x04100010`), not register 11 (D7, D8, D9, E1).
- `TOPICS.md` pipelines row: `vsar` is now treated as ACC-slice read **and**
  write, adding a write-back/RAW hazard to the reordering and accumulator
  analysis (D1, D2).
- `TOPICS.md` new row “Runtime memory high-water telemetry”: adds the sampled
  8,273,224-B exact-G5L2 receipt and its limits, the non-transferable 14,144-B
  paint-run stack value, and libdragon's current-use-only heap API (A6–A9, D5).
- `QAT_CONTRACT.md` unchanged: no adopted finding changes its Q13/Q6 integer
  contracts; the VSAR and heap findings are RSP-side.
