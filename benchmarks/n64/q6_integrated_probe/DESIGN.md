# Q6 integrated cartridge-stream pilot

**HOST implementation / ANALYTIC preregistration, UNCLEAN. No independent review.**
No PHYS capture, EMU completion, speed, quality or clean-data result exists for
this ROM. Q6 is the project's fixed-point group-scale numerical contract; the
weights here are packed four-bit integers, not six-bit weights. PI is the
Peripheral Interface cartridge DMA engine. SP DMA moves data between RDRAM and
the signal processor's local memory. RSP is the Reality Signal Processor. M is
the number of positions sharing a weight block, not an accepted-token count.

The question is whether next-block cartridge PI can overlap the existing correct
32-row by 512-column consumer, including SP transfers, RSP computation and CPU
control. All next-block dependencies are known in advance. The scales stay
resident in RDRAM; this does not price arbitrary expert routing or metadata
streaming. A and S are respectively the kernel's shared-weight and matched
single-position schedules.

## Evidence and scope

`sco155_advice.md` is the exact HOST advice body from SCO-155 report revision
`2de09663-6646-448f-9a9a-658dc00506ce`, SHA-256
`faae3bcca1535216bb98bfbae8acdff11794f083b2bafac96131bdbe62c2b623`.
Its failing-kernel warning uses an older packet. The task's newer PHYS diagnostic
confirmation is recorded in the pinned upstream `RESULT.md`, source `74b0fd3a`,
ROM `f901620c754bfc8bdd55a29bc746e0eae6c45c43aef50dbdd9bb4ae5598a8cdc`.
Those raw captures were not opened for this HOST task. SCO-113 was cancelled with
no report at the 2026-10-29 09:33Z read; no separate Web Pro answer was available.
Advice is not a measurement or authority for a console session.

This implementation covers the production I0–I3 questions, the five requested
controls and the one-block/16-block fill-and-drain comparison. It does not
implement SCO-155's separate equal-duration PI/SP train, safe-M=1 DMEM-port or CPU
stress panels. It has no claim about their interference coefficients. Eight
whole randomized pilot blocks meet the task's minimum seven repetitions; the
advice's >=20 fresh-block confirmation remains separate work.

**Source-derived boundary correction:** upstream `main_q6.c`,
`submit_candidate_commands` and `rsp_multipos_q6.S`, `DMAIn`/`DMAOut` paths already
include SP input/output in the first-write-through-wait timer. The upstream
RESULT phrase “excluding input and output transfers” and the task's narrower
compute-only description do not match those source paths. Use the measured raw
ticks as a prior for the complete consumer, with a changed CPU observer, and do
not add the same SP bytes again. This finding is about source boundaries; it is
not new physical timing. The new integrated ROM adds genuine PI weight arrival.

## Schedule and controls

For M=1/2/4/8 and q=1/16, run A/S with:

| Condition | Timed work | Output check |
|---|---|---|
| N | One queue syncpoint/drain per block, no data DMA or multiply-accumulate | Canonical zero digest, matching upstream N table |
| serial | Current-bank PI complete → eight group commands → output-DMA drain | Every block, elementwise int64 oracle and table digest |
| PI-only | Same cartridge sequence and alternating RDRAM targets, no compute | Zero output digest; final PI occupants byte-hashed |
| SP/RSP-only | Same consumer with distinct resident RDRAM banks, no PI | Every block, elementwise int64 oracle and table digest |
| concurrent | First PI fill; next-bank PI while current consumer runs; final drain | Every block, elementwise int64 oracle and table digest |

The null is deliberately named a descriptor/drain control. It does not execute
eight N overlay commands (upstream N writes zero output through SP DMA). Null
subtraction is a derived, paired diagnostic, not removal of all hardware/setup
cost. Retain raw intervals. A negative adjusted interval is rejected.

There are 32 resident admission cases: four original fixtures × four M values ×
two commands, q=1. Then eight repetitions of 80 production cells, 640 cases.
Fisher-Yates with a fixed xorshift32 seed randomizes each full repetition. Roles
swap every two repetitions, and next-PI-first/current-consumer-first launch
alternates each repetition. q=1 has no next bank and cannot demonstrate overlap.
No matrix continues after its first error. Distinct banks detect stale-buffer
reuse even though multiple consecutive transfers use the same buffer addresses.

```mermaid
sequenceDiagram
    participant PI as Cartridge PI
    participant RAM as Two RDRAM buffers
    participant RSP as SP DMA and Q6 RSP
    PI->>RAM: Bank 0 into buffer 0
    Note over PI,RSP: Start after bank 0 completion
    par Next block
        PI->>RAM: Bank 1 into buffer 1
    and Current block
        RAM->>RSP: Buffer 0 inputs
        RSP->>RAM: Bank 0 outputs and drain
    end
    Note over RAM,RSP: Reuse buffer 0 only after its consumer drain
```

Only the RSP writes SP descriptors. CPU PI submission and consumer work use
different buffers. The kernel serializes DMEM transfers and compute; there is
no unproven M=8 second weight buffer in DMEM. All four original fixtures' bank-0
goldens are pinned, and the independent Python oracle checks 64 fixture/bank
combinations across all four M values. Other banks vary packed weights and
nonuniform scales. No dataset, trained model or lockbox role is used.

## Layout, ownership and work ledger

The final linker map and receipt pin actual RDRAM bases. The stack enters at
`0x801f0000`; BSS must end below `0x80100000`, and RSPQ heap is capped at
`0x80180000`. No allocation occurs in a timed interval. PI data starts on a
2 KiB-aligned address and is surrounded by 2 KiB guards. Each weight buffer is
8 KiB; their containing guarded objects are 12 KiB apart. RDRAM-resident banks
occupy 128 KiB. Raw capture is a 581,128-byte fixed-size object, below the heap.

| Buffer | Producer → consumer | Cache/completion protocol |
|---|---|---|
| PI weights, two × 8 KiB | Cartridge → PI → SP | Clean/invalidate exclusive destination before timing; PI busy/I/O idle before SP submit; CPU does not access during stream; invalidate then hash final occupants after timing |
| Resident weights | CPU → SP | Build and write back before timer |
| Group activations, metadata/scales/sums | CPU → SP | Build and write back before timer; M-contiguous positions inside each group |
| Per-block output planes | SP → CPU | Clean/invalidate before timer, output DMA drain before end, invalidate before elementwise check |
| Raw records | CPU → cartridge reserved log region | Compact RDRAM stores during work; write back/export after all timing |

At the installed toolchain, linked DMEM state starts at `0x220`, constants start
at `0xfc0`, and `_data_end` is `0x1000`. The original assembly is copied unchanged.
Relative live ranges: activations `+0x000..+0x400`, current weights
`+0x400..+0x800`, metadata `+0x800..+0x940`, dot scratch `+0x940..+0x960`, low
outputs `+0x960..+0xb60`, high outputs `+0xb60..+0xd60`, reserved trace-pointer
area `+0xd80`, constants `+0xda0..+0xde0`. Only M-live portions are used at smaller
M. There is no space for a second 1 KiB full group at M=8. IMEM linked text is
2,184 bytes, ending at local `0x888`, within 4 KiB.

For each 32×512 block, A has 17 input plus 2 output SP requests and
`8256+1184M` bytes; S has `16M+1` input plus 2 output requests and `64+9376M`
bytes. Both submit eight Q6 group commands and compute `32*512*M` logical MACs.
Metadata includes the 64 resident scale bytes and `32M` sum bytes. SP output is
`128M` bytes. PI moves exactly 8192 weight bytes per block in serial/concurrent
and PI-only. Descriptors/queue traffic and CPU observer work are inside total
ticks but are not misreported as SP payload bytes.

The cartridge image is 4 MiB. Code/data stay below offset `0x100000`; 16 packed
weight banks occupy `[0x100000,0x120000)`. The reserved capture capacity is
`[0x200000,0x300000)` within this ROM. Only after the matrix does the guest enable
SC64 ROM writes, export the raw object there, and restore the previous enable
value. No SD or external file path is used by the guest. A 32-byte SRAM mailbox
holds generation, completion and raw checksum. Start advances the mailbox
generation and writes an incomplete capture header before timed work. Post-run
full readback must equal the uploaded ROM outside the declared written payload.

## Observation and acceptance limits

`sync; mfc0 Count` with a compiler memory clobber retains 32-bit modular endpoints.
Per block, retain PI issue/submitted/idle-observed and RSP command submission/
output-drain-observed stamps, output/weight hashes, guards and PI polls/status.
Total elapsed includes first fill, CPU scheduling and final drain; preparation
and scalar validation have separate endpoints. A PI completion observed after
waiting on RSP is an upper endpoint bound, not its exact service completion.
SP input, RSP arithmetic and SP output have no independent CPU Count endpoints
inside this unmodified kernel. Missing such counters must not be replaced with
invented hardware stall cycles. No USB/AUX/log transport occurs in a case.

Forty-five raw boot/end state words include Pak MODE/REF_ROW and RI_CURRENT_LOAD/
RI_REFRESH. **Amendment 1 (policy v2, registered after the first capture was
rejected and before the second boot; see `preregistration.json`):** the MODE
current-control field of every chip (`0x00C0C0C0`) and RI_REFRESH bit 16 are
masked, REF_ROW of every chip is recorded but not compared, and every other bit
must equal boot. The original text here said no dynamic mask exists and that
rejection is never repaired by masking; policy v1 followed that and rejected
the first capture, and v2 restores the whitelist the accepted boundary matrix
already used (commit `2ab63b0d`). The first capture stays rejected. Boot PI
must be 64/18/7/3, VI off and observed other engines idle (DP status `0xA8` is
the normal idle value; only command-busy and DMA-busy count). No Pak timing
field or RI register is written. **Amendment 2 (fast-PI variant):** the guest
sets PI DOM1 (lat,pwd,pgs,rls) to (5,4,15,0) after the boot snapshot, verifies
the readback (otherwise the run ends as failed evidence), and restores the boot
values before the end snapshot, so the end state equals the boot state. No
USB, AUX or capture access occurs while the fast timing is set. MI upper-mode
writes are solely the existing odd RDRAM-register read protocol.

`verify_capture.py` binds raw bytes to the ROM, readback, preregistration, source
hashes, linked buffer addresses, live UUID marker, generation token, mailbox,
work ledger and exact randomized order. It performs no device operation. Its
strict PASS is diagnostic HOST verification and always has
`physical_acceptance=false`. Apparatus, host quiet and lock/park provenance
references still need truthful recording by the Lead. It is not cryptographic
authentication of a physical console or a clean-data result.

`preregistration.json` contains provisional ticks for every M/q/A/S condition,
the unvalidated 64 KiB→8 KiB PI size extrapolation, full/partial/no/harmful overlap
interpretations and the fixed stopping rule. No confirmation statistics or
model throughput inference is permitted from eight pilot blocks.

Primary corpus references inspected locally: libdragon stable
`e356bf3f56f7afbf7e5246329562f145965cfdfc`, `src/dma.c` raw async functions and
`include/rspq.h` syncpoints; corpus SGI RSP Guide source notes, printed pp.96–97
(8-byte alignment, one active plus one pending DMA, single-port DMEM); SGI RCP
header source notes CVS1.21 (1998-07-31) for PI and separate RI/MI register groups.
The receipt hashes the installed libdragon archive/toolchain; a source snapshot
is not a claim that the installed binary matches an upstream commit byte for
byte. No private manual text or raw physical capture was copied.
