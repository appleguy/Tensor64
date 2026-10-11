# VR4300 / VR4310 D-cache allocation, CACHE operations, and 64-bit scratchpad execution

**Date:** 2026-10-10  
**Portfolio lane:** H — Hardware & Execution  
**Status:** Vendor-manual-backed architecture/timing model; exact per-op CACHE latencies and sustained scratchpad throughput are **not physically measured**.  
**Scope:** Nintendo 64 CPU-NUS (VR4300/R4300i); VR4310 documentation consulted only where it covers the shared ISA and cache behavior. Not an RSP DMEM study.

## Decision summary

1. The N64 CPU has an **8 KiB direct-mapped, write-back, virtually indexed / physically tagged D-cache**, **512 × 16-byte lines**. The 16 KiB I-cache instead has 32-byte lines. The D-cache index is VA[12:4]; addresses spaced 8192 bytes apart conflict even if physical tags differ. [1, §11.2; 2, appendix A.3.1]
2. **CACHE 0x0D = Create_Dirty_Exclusive_D**: allocate or retag the indexed 16-byte line for the specified physical address and set **valid, dirty** without fetching the new line's previous bytes. If an *unrelated* valid dirty line occupies the same index, its old contents are written back first. The new line's data bytes must be treated as **uninitialized** until the program writes **all 16 bytes**. [1, §16 CACHE operation table, p.404]
3. **CACHE 0x11 = Hit_Invalidate_D**: only if the physical tag matches and the line is valid, mark it invalid; **do not write dirty data to RDRAM**. This intentionally discards CPU modifications. A missing line is a no-op. Use **CACHE 0x15 (Hit_Write_Back_Invalidate_D)** if contents must survive or become visible to DMA. [1, pp.402–404; 3]
4. **Latency honesty:** the manual documents the *normal D-cache miss* cost as **8–9 PCycles + M** for the critical-doubleword refill (M = memory access time), and a **one-PCycle DCache-busy stall** when a store hit is immediately followed by another D-cache user. It **does not publish a unique fixed cycle count for 0x0D or 0x11**, and 0x0D can trigger a variable-latency eviction writeback. [1, §§4.6.7–4.6.8, 11.3.2]
5. **LD/SD/DADDU** use full 64-bit internal data paths and 64-bit GPRs; the N64's external SysAD is only **32 bits**. At fixed hit rate, a doubleword load/store moves twice the payload of a word load/store with **one ISA instruction**, but there is still only one scalar issue slot per PCycle. No claim of a measured 2× speedup follows. [1, §§3, 4, 11; 4; 5]

## 1. Exact organization, addresses, and states

| Property | D-cache | I-cache |
|---|---|---|
| Total | 8192 B | 16384 B |
| Mapping | Direct-mapped | Direct-mapped |
| Line | 16 B = 2 × 64-bit doublewords | 32 B = 8 instructions |
| Lines | 512 | 512 |
| Index | VA[12:4] | VA[13:5] |
| Tag | Physical page tag, valid, dirty | Physical page tag, valid |
| Policy | Write back | N/A |
| Data-array interface | 64-bit internal | 64-bit fetch interface |

For an aligned virtual address A in a cached, translated/valid region:

    line_index(A) = (A >> 4) & 0x1ff
    line_base(A)  = A & ~0xf
    conflict(A,B) if ((A ^ B) & 0x1ff0) == 0

These index equations explain *where* a line lands, **not** whether its physical tag matches. Cached RDRAM is accessed through **KSEG0 (0x80000000...)** or an appropriately cached TLB mapping; KSEG1 (0xA0000000...) is uncached. Do **not** issue these CACHE operations on KSEG1 or speculate that arbitrary cartridge ROM ranges are safe as cacheable addresses: §16 specifies undefined behavior for CACHE on uncached addresses. [1, pp.402–403; 6]

D-cache states are **I** (invalid), **C** (valid clean), and **D** (valid dirty). The cache is *not* a true programmer-addressable SRAM: replacement, interrupts, compiler stack traffic, aliases, and other code can evict its lines. "Scratchpad" below means a deliberately confined **cached RDRAM window** whose lines remain resident under measured conditions; cache content is not independent of the backing RDRAM allocation. [1, §11.5]

## 2. Instruction encoding and exact semantic transitions

MIPS CACHE encoding: major opcode binary 101111 (0x2f), rs = base GPR, rt/op = a five-bit CACHE sub-opcode, immediate = signed 16-bit offset. op[1:0] = cache selector (01 = primary D); op[4:2] = operation. An address translation/tag check still matters for the hit operations. [1, pp.402–404; 3]

| Code | op[4:2] / cache | Operation | New-state/effect | External RDRAM traffic |
|---|---|---|---|---|
| **0x0D** | 3 / D | Create_Dirty_Exclusive | Selected line gets requested physical tag, **valid dirty** | **No refill read**; possible writeback of displaced *dirty* line |
| **0x11** | 4 / D | Hit_Invalidate | Matching valid line becomes **invalid** | **No writeback**, dirty data discarded |
| 0x15 | 5 / D | Hit_Write_Back_Invalidate | Matching line becomes invalid; dirty line written back | Dirty hit: writeback |
| 0x01 | 0 / D | Index_Write_Back_Invalidate | Invalidates slot by index; writeback as specified in vendor table | May write back; not tag-selective |

**CDE state machine** (the input index is determined by VA; tag by translated PA):

~~~text
                     CACHE 0x0D requested for address A
                                  |
                  compare selected slot tag with PA(A)
                                  |
           +----------------------+---------------------+
           |                      |                     |
      matching line         different clean/        different valid
      (any valid state)      invalid old line         dirty old line
           |                      |                     |
           |                      |             enqueue/write back OLD
           |                      |             16 B using OLD tag
           +----------------------+---------------------+
                                  |
                     tag := PA(A); valid := 1
                            dirty := 1
                     NO NEW-LINE READ
                                  |
                    software MUST write all 16 B
                    before reading / exposing line
~~~

**Hit invalidate**:

~~~text
CACHE 0x11(A)
  if slot is valid and physical_tag(slot) == physical_tag(A):
      state(slot) = INVALID        # no writeback, even if dirty
  else:
      no state change             # never fetches a missed line
~~~

CDE on an already matching line still marks that line dirty. **CDE does not itself initialize data RAM or clear its contents.** Even if a load happens to return old bytes after CDE, they are not a valid initialization contract. Never use it for read-modify-write of only part of a line. [1, pp.402–404]

## 3. How CDE removes the store-miss refill

Ordinary **store to a missing D-cache line** is write-allocate. The R4300 fetches the 16-byte block from RDRAM (critical doubleword first), merges the narrower store, and may separately write back the line that was displaced. [1, §11.3.2, pp.280–281]

~~~text
Ordinary cold store:
 SD / SW -> tag miss -> (old dirty? writeback old line) -> READ NEW 16-B LINE
         -> merge store data -> dirty line in D-cache

Explicit full-line overwrite:
 CACHE 0x0D -> (old dirty? writeback old line) -> retag, valid+dirty
            -> SD [line+0] -> SD [line+8]
            -> NO READ NEW 16-B LINE
~~~

**Saved reads:** one 16-byte refill per newly allocated line, conditional on the ordinary control actually missing. This is *not* a blanket 16-byte reduction in all bus transactions, because old dirty victims still need writeback and later output may need flushing. There is also an extra CACHE instruction per allocated line. Let:

- L = number of *cold* destination lines fully overwritten;
- R = cost of 16-byte RDRAM refill (including miss controller / memory wait);
- C = non-evicting 0x0D execution + interlock cost;
- W = displaced dirty-line writeback cost;
- S = identical payload-store cost in the two variants.

Then, approximately (per L lines, assuming matched victim states and no overlap):

    T_normal ≈ L * (R + W + S)
    T_CDE    ≈ L * (C + W + S)
    saving   ≈ L * (R - C)

R is **not** simply sixteen bytes divided by a quoted bandwidth. The NEC vendor table for normal refill gives **8–9 + M PCycles**, where M is the memory access latency in CPU cycles, before considering other interference. Dirty eviction timing / overlap can change the observed difference. CDE helps most when the destination was not already resident and is completely overwritten. If the destination is a D-cache hit, ordinary stores already avoid refill, so CDE can be overhead. [1, §§4.6.6–4.6.8, 11.3.2]

**Safety preconditions:** align the destination to 16 B, use a length divisible by 16, ensure that every byte of every created line is overwritten, do not overlap unrelated data in the edge lines, and guarantee that the physical backing RDRAM remains owned/stable. To share generated data with RSP/PI/RDP or another DMA consumer, **write back** the dirty D-cache lines. To receive DMA-written data, invalidate before CPU reads, obeying line ownership/alignment. Discarding dirty data using 0x11 *after* producing an output loses that output. [6; 7]

## 4. Cycle behavior: what is actually known

The NEC manual describes five stages (IC, RF, EX, DC, WB) and a typical **one-instruction-per-PCycle** scalar issue rate. One PCycle on retail N64 is nominally **1 / 93.75 MHz ≈ 10.667 ns**; CP0 Count increments at half PClock, hence **two PCycles per Count tick**. Tensor64's accepted physical Count calibration is 46,875,216.6578 ticks/s, corresponding to 93,750,433.3156 nominal-derived PCycles/s. Converting measured Count deltas to cycles requires multiplying by **2**, and short regions require baseline and phase-aware controls. [1, §§4.1, 6.3.3; 4]

| Case | Vendor-manual-supported timing | Practical interpretation |
|---|---|---|
| Pure scalar integer ADDU/DADDU | one instruction can issue per PCycle in a full pipeline | 64-bit add is **not** two 32-bit adds and is not a SIMD instruction |
| D-cache hit load LW/LD | D-cache read access uses **1 PCycle** | Back-to-back independent hit loads can target one issued instruction/PCycle; immediate load-use interlock is **1 PCycle** |
| D-cache hit store SW/SD | store address/tag then data write across **2 PCycles** | If next instruction also needs D-cache, **one extra DCB stall**; alternating independent ALU work may fill this gap |
| Ordinary D-cache miss | **8–9 + M PCycles** (Table 11-1; critical-doubleword path) | External-memory cost, not constant |
| CACHE 0x0D, no dirty victim | **No fixed per-op latency published** | At least an instruction + tag/state work; a 2-PCycle D-cache operation may cause COp interlock |
| CACHE 0x0D, dirty victim | **No fixed per-op latency published** | Same plus possible variable-latency old-line writeback; no new-line read |
| CACHE 0x11, hit or miss | **No fixed per-op latency published** | Tag-selected invalidation; no data refill or writeback |
| CACHE 0x15, dirty hit | **No fixed per-op latency published** | External writeback; do not budget as tag-only |

**Do not import cycle numbers from other MIPS cores.** NEC §4.6.8 states that an instruction-cache CACHE operation can stall the pipeline, and a data-cache CACHE operation taking two D-cache PCycles can stall at DC; it does *not* list 0x0D=2 or 0x11=1 as guaranteed retire intervals. The cache op's standalone issue-to-completion time, repeated op throughput, and interaction with neighboring SD/LD require **physical-console measurement**. [1, pp.111–112; 8]

There is a sometimes-confusing distinction between *two-cycle store residency of the D-cache* and a claim that an SD takes "two instructions." Both SW and SD are single instructions. A store followed immediately by another D-cache user incurs the documented DCB conflict; carefully scheduled ALU instructions can hide the conflict, though the throughput of the full kernel depends on the instruction mix.

## 5. 64-bit instruction comparison on an L1-resident window

| Instruction | Payload / arithmetic | Issue target, no hazards | Limiting condition |
|---|---|---|---|
| LW | one 32-bit word | ≤ 1 instr / PCycle | dependent next instruction stalls 1; cache must hit |
| LD | one aligned 64-bit doubleword | ≤ 1 instr / PCycle | same single load-use slot; 8-byte address alignment |
| SW | one 32-bit word | ≤ 1 instr / PCycle | subsequent memory op can incur DCB stall |
| SD | one aligned 64-bit doubleword | ≤ 1 instr / PCycle | same DCB issue; 8-byte alignment |
| ADDU | 32-bit arithmetic; sign-ext result | ≤ 1 instr / PCycle | integer data hazards; no two-wide issue |
| DADDU | full 64-bit arithmetic; no overflow trap | ≤ 1 instr / PCycle | same issue slot; **not** dual-lane 32-bit SIMD |

For a **16-byte line**, 32-bit scalar stores need **4 SW** vs **2 SD**; similarly **4 LW** vs **2 LD** to read it. That is a 2× reduction in *memory-instruction count* for aligned whole-line traffic, not necessarily a 2× reduction in runtime. A pure L1-hit independent-load issue **upper bound** is 8 B/PCycle with LD versus 4 B/PCycle with LW, or about **750 MB/s** versus **375 MB/s** at 93.75 MHz (decimal units). The store-hit pairwise DCB model yields a **naive adjacent-store schedule** of roughly one memory store per two PCycles, equivalent to 375 MB/s for SD or 187.5 MB/s for SW *before loop/CACHE overhead*, not measured sustained bandwidth. Interleaving ALU can fill the stall slot; cache hits, dependencies, interrupts, and instruction fetch alter the result. [1, §§4.6.5–4.6.8, 11; 4; 5]

64-bit register addition can also execute two **independent packed lanes** if the algorithm deliberately masks carries or uses bounded bit-sliced arithmetic, but DADDU itself propagates carries across the full 64-bit word and is **not naturally two independent 32-bit additions**. Neither LD/SD nor DADDU makes the R4300 an eight-lane RSP replacement. For N64-native SLM design, its most credible roles are control, address generation, packed integer manipulation, and very small working-set operations.

## 6. Assembly: initialize scratch lines without reading RDRAM

Example is a **leaf routine**: args a0 = cached 16-byte-aligned RDRAM destination; a1 = number of 16-byte lines (1–512 recommended for resident scratch); return void. It overwrites each 16-byte line with zero; the target must not alias active stack/code data at the same cache indices.

~~~asm
    .set mips3
    .set noreorder
    .text
    .align 2
    .globl t64_cde_zero_lines
    .ent t64_cde_zero_lines
t64_cde_zero_lines:
    beqz    $a1, 2f
    nop
1:
    cache   0x0d, 0($a0)       # Create_Dirty_Exclusive_D; NO new-line fetch
    sd      $zero, 0($a0)      # 8 bytes of line
    sd      $zero, 8($a0)      # other 8 bytes; full line now defined
    addiu   $a1, $a1, -1
    bnez    $a1, 1b
    addiu   $a0, $a0, 16      # branch-delay slot: advance destination
2:
    jr      $ra
    nop
    .end t64_cde_zero_lines
~~~

**Do not** replace the two SD instructions with a single SD: half of the line would be undefined. An SD only writes one 8-byte half-line. A new line at address A and another at A+8192 conflict; do not pretend both can remain resident. For repeatedly reused scratch, benchmark a working set **smaller than 8 KiB** to reserve space for unrelated cached traffic.

**Invalidate dead scratch (intentionally discard dirty data; NOT a flush):**

~~~asm
    .set mips3
    .set noreorder
    .text
    .globl t64_discard_lines
    .ent t64_discard_lines
t64_discard_lines:
    beqz    $a1, 2f
    nop
1:
    cache   0x11, 0($a0)       # Hit_Invalidate_D, matching line only
    addiu   $a1, $a1, -1
    bnez    $a1, 1b
    addiu   $a0, $a0, 16
2:
    jr      $ra
    nop
    .end t64_discard_lines
~~~

**When the content is an output for main memory / DMA, replace 0x11 with 0x15** (Hit_Write_Back_Invalidate_D). That necessarily has a writeback cost on dirty lines. No external producer should modify the buffer concurrently with any dirty CPU resident cache line.

**LD/SD hit-window arithmetic, with one independent instruction between last load and consumer:**

~~~asm
    .set mips3
    .set noreorder
    .text
    .globl t64_sum_u64_pairs
    .ent t64_sum_u64_pairs
t64_sum_u64_pairs:              # a0 = cached aligned input; a1 = line count
    daddu   $v0, $zero, $zero  # 64-bit accumulator
    beqz    $a1, 2f
    nop
1:
    ld      $t0, 0($a0)
    ld      $t1, 8($a0)       # no consumer of t0 yet
    daddiu  $a0, $a0, 16      # separate LD(t1) from its use
    daddu   $t2, $t0, $t1
    daddu   $v0, $v0, $t2
    addiu   $a1, $a1, -1
    bnez    $a1, 1b
    nop
2:
    jr      $ra
    nop
    .end t64_sum_u64_pairs
~~~

This sums *two unsigned 64-bit words per line modulo 2^64*, not four independent 32-bit lanes. The instruction schedule is a reasoned starting point, **not a verified cycle-perfect schedule**.

### Calling convention / ABI contract

- N64 code runs in **32-bit kernel virtual-address mode**, but the silicon can execute MIPS III 64-bit GPR instructions (LD, SD, DADDU) there. These opcodes are not valid in 32-bit user/supervisor mode. [1, §16; 5]
- **Do not infer an ABI from the processor's 64-bit ISA.** Nintendo/libultra historically uses a 32-bit ABI; modern libdragon supports 64-bit CPU instructions and its current toolchain has an **O64 default**. Validate the actual ELF ABI, compiler flags, and build before mixing objects. [5; 9]
- The demonstrated functions require only **a0 = pointer, a1 = line count** and use **t0–t2** as caller-saved temporaries; **ra** is returned unchanged. The first two argument registers are compatible with the relevant convention, so no 64-bit C argument-layout assumption is needed. **v0** returns a 64-bit scalar only when the caller's ABI supports that return contract. No stack frame is allocated, so s0–s7 and sp are unchanged.
- **ra** is the link/return address; a0–a3 are argument registers, v0/v1 are return-value registers, t-registers are caller-saved, s-registers are callee-saved, sp is stack pointer, gp is global pointer, zero is hard-wired zero. Avoid $at and implicit pseudo-op expansion; the samples use explicit branch-delay-slot scheduling under .set noreorder.
- Compile/assemble for **MIPS III / VR4300**, big-endian N64 target, with the project's libdragon toolchain. Validate disassembly (real CACHE opcode, SD vs SW), linker ABI, address alignment, and the C declaration. For a truly mixed O32/O64 interface, use explicit assembly wrappers and ABI checks instead of guessing how 64-bit C arguments are split.

## 7. Physical hardware test plan (not executed here)

Do **not** consume Tensor64's serialized physical-console slot ahead of higher-priority U05/U08 work. When authorized, add an H-lane benchmark ROM with a tiny well-warmed I-cache loop and CP0 Count measurements, record the *actual* CPU/SC64/RDRAM environment, and preserve raw data.

| Case | Preparation and control | Distinguishing measurement |
|---|---|---|
| A | Full-line SD overwrite of clean/cold destination **without** CDE, 16 B aligned | Ordinary store-miss + refill baseline |
| B | Same destination, invalidate first, then 0x0D + two SD | CDE benefit after subtracting extra CACHE instruction |
| C | Already-resident full-line overwrite; plain SD versus CDE+SD | Identifies when CDE overhead loses |
| D | Map dirty victim to same VA[12:4] before CDE; compare clean victim | Writeback penalty of CDE; no new-line read claim |
| E | 0x11 on clean hit, dirty hit, miss; verify backing RDRAM via **uncached alias after invalidation** | Confirm dirty discard / tag-match behavior; cache cycle distribution |
| F | 0x15 dirty/clean hits, then inspect RDRAM | Distinguish writeback path from invalidate |
| G | Independent cached LW, LD, SW, SD, ADDU, DADDU streams; adjacent vs ALU-interleaved stores | PCycles per instruction and payload byte; DCB stall |
| H | LD followed immediately by DADDU versus independent intervening op | One-cycle load-use interlock |
| I | Repeat across 4, 8, 16, 64, 256, 512, 513+ lines and offsets 0/4096/8192 | Residency / direct-map conflict thresholds |

**Experimental controls:** first initialize authoritative RDRAM contents (using uncached alias only when lines are invalidated and no dirty alias remains), reserve scratch separate from stack and ISR data, stabilize I-cache/code path, use equal-sized fully unrolled kernels or model loop overhead, randomize A/B case order, prewarm comparison cases appropriately, mask interrupts *only in a controlled benchmark section*, and do not use PING/SC64 telemetry within timing windows. Read CP0 Count around many repetitions and subtract matched empty-harness cost; serialize/hazard-test MFC0 reads with the project's accepted physical Count technique. Each reported delta is Count ticks × 2 PCycles/tick. Capture distributions and bus-contention conditions, and never present emulator behavior as physical-console timing.

**Suggested reporting fields:** ROM SHA, git SHA, compiler/binutils flags, cache operation & line states, kernel bytes/disassembly, number of lines, pointer virtual/physical addresses and alignments, warm-up sequence, raw Count samples, calibrated Count Hz, median/p10/p90, inferred PCycles/op (with amortized loop overhead), pass/fail of backing-RDRAM correctness oracle, and whether RSP/PI activity was disabled or controlled.

**Acceptance gates:** CDE must reproduce every byte after complete overwrite and exhibit no new-line read-dependent miss penalty when a victim is clean; 0x11 must discard a dirty hit without changing RDRAM; 0x15 must preserve it. A performance claim requires several physical repeats, not manual-derived algebra alone. Any unexplained traffic, speed change, or timing regime shift is a **new investigation**, not a number to smooth away.

## 8. Tensor64 architecture implications

- Use CDE for **full-line, write-only, cold scratch/output allocation**, not for small/partial updates, hit-heavy small tensors, or arbitrary RDRAM address ranges.
- Allocate CPU scratch with **16-byte alignment** and strategically avoid simultaneous working sets colliding modulo 8192. A nominal 8 KiB scratch allocation can be physically fragile if the stack shares its indices.
- Prefer LD/SD for **aligned bulk 64-bit data movement** when the CPU genuinely consumes both halves, but preserve mathematical correctness: DADDU is a single 64-bit sum, not two 32-bit SIMD lanes.
- For RSP DMA handoff: **writeback dirty CPU output** before RSP reads; **invalidate CPU cache lines** when RSP or PI produced the latest bytes. Hit_Invalidate deliberately trades away dirty CPU data.
- Model cache allocation as line-level state transitions plus optional displaced-line writeback. Keep **CDE latency**, **Hit_Invalidate latency**, and **SD/LD measured steady-state CPI** as separate unknown physical parameters until calibrated.

## References

[1] NEC, *VR4300, VR4305, VR4310 64-Bit Microprocessor User's Manual*, U10504EJ7V0UM00, especially §§4.6.5–4.6.8 (pp.110–112), 11.2–11.5 (pp.275–285), 16 CACHE (pp.402–404), and LD/SD/DADDU opcode entries. Primary vendor source: https://hack64.net/docs/VR43XX.pdf

[2] MIPS Technologies / SGI, *R4300 RISC Processor Specification*, rev. 2.2, appendix A.3.1: https://ultra64.ca/files/documentation/silicon-graphics/SGI_R4300_RISC_Processor_Specification_REV2.2.pdf

[3] Linux MIPS cache-operation constants, corroborating 0x0D, 0x11, and 0x15 instruction encodings: https://android.googlesource.com/kernel/common/+/deprecated/android-3.10-adf/arch/mips/include/asm/cacheops.h

[4] RustyN64 timing supplement, independent vendor-manual cross-check; **secondary source, not physical N64 measurement**: https://github.com/doublegate/RustyN64/blob/main/ref-docs/2026-07-20-vr4300-timing-supplement.md

[5] Nintendo, *Nintendo 64 Programming Manual*, CPU / 32-bit addressing and 64-bit integer instruction context: https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro03/03-05.html

[6] Libdragon, *N64 System Interface* (cached vs uncached address aliases and cache ownership APIs): https://libdragon.dev/ref/group__n64sys.html

[7] Nintendo, *Nintendo 64 Programming Manual*, DMA/cache coherency, dirty writeback, alignment: https://ultra64.ca/files/documentation/online-manuals/man/pro-man/pro03/03-06.html

[8] MIPS Technologies, *MIPS32 1004K Processor Core Family Software User's Manual* contains unrelated cache timing numbers: **NOT applicable to VR4300**. Negative control against cross-core cycle attribution: https://s3-eu-west-1.amazonaws.com/downloads-mips/documents/MD00638-2B-1004K-PRG-01.20.pdf

[9] Libdragon modern toolchain source, ABI defaults and VR4300 GCC configuration: https://github.com/DragonMinded/libdragon/blob/trunk/tools/build-toolchain.sh
