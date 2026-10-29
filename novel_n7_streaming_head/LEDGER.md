# N7 byte, operation and live-memory ledger

**ANALYTIC accounting using HOST-validated block decisions; UNCLEAN.** The
prototype executes from host RAM. It performs no PI or SP DMA. The byte counts
below describe a possible streamed-B implementation. They are not measured
traffic, an implemented N64 schedule, or a whole-model fit.

## Fixed 16K/rank-128 payload

| Component | Codes | Q15 scales | Total bytes | Dot MACs per complete head |
|---|---:|---:|---:|---:|
| A transpose, 128×512 | 32,768 | 256 | 33,024 | 65,536 |
| B transpose, 16,384×128 | 1,048,576 | 8,192 | 1,056,768 | 2,097,152 |
| Both factors | 1,081,344 | 8,448 | **1,089,792** | **2,162,688** |

These reproduce the scenario term in plan §6c. They are not evidence that the
MoE/Engram candidate fits RDRAM. The separate untied input embedding and all
trunk/KV/Engram/runtime allocations remain outside this head-only ledger.

## 128-row blocks: cold traffic

There are 128 blocks. Code planes require two 4,096-byte reads per fetched
block; scale planes require two 32-byte reads. Total **8,256 bytes/block** and
**four DMA calls/block** without repacking. Original group-major row order is
retained. No factor reads are charged for skipped blocks. Metadata payload is
read once per block plus a 96-byte header; no block-order file exists.

| Traffic case | Full B scan | Intervals | Centroid + L1 |
|---|---:|---:|---:|
| Metadata payload | 0 | 131,072 | 67,584 |
| Metadata header | 0 | 96 | 96 |
| No skipping: total B + metadata | 1,056,768 | 1,187,936 | 1,124,448 |
| No skipping: additional bytes | 0 | 131,168 (+12.41%) | 67,680 (+6.40%) |
| One block fetched: total B + metadata | 1,056,768 | 139,424 | 75,936 |
| One block fetched: saved bytes | 0 | 917,344 (86.81%) | 980,832 (92.81%) |
| Minimum blocks skipped for positive net bytes | 0 | 16 | 9 |

The last two rows describe favorable synthetic queries only. With a streamed A,
add 33,024 bytes to **every** total; the absolute savings are unchanged. With
resident A, its PI charge is zero for every arm. With resident metadata, its
initial read is amortized, but it consumes 131,168/67,680 bytes of RDRAM and all
bound computation remains. With **resident B**, full-scan PI factor traffic is
already zero; this experiment makes no PI-saving claim for that placement.

Small scale reads are rounded up to 16 bytes in the transfer ledger, and the
image must include safe end padding. Thus B=8 transfers 544 bytes/block rather
than 516 payload bytes; B=32 transfers 2,080 rather than 2,064. This is why
extremely small blocks can lose even before their larger metadata is counted.
Full B baseline is charged its four contiguous plane reads, not the inflated
small-block transfer total. Metadata DMA call count assumes streaming one
record at a time; coalescing/residency would alter scheduling and memory.

All destination staging buffers are proposed 16-byte aligned. Cartridge starts
are even, and lengths are even. This follows the local Nintendo Functions
Reference's PI/EPI API alignment guidance (8-byte RDRAM minimum, 16 recommended
for reads, 2-byte device addresses/lengths), **documented-source guidance only**.
No unsupported hardware alignment tolerance is assumed. RSP command-1 rows
require multiples of 32; B=8 is CPU-only here. A port must separately handle
padded tails and the 4 KiB RSP memories. A 128-row PI buffer is an RDRAM object,
not an assertion that 8,256 bytes fit in DMEM.

## Online arithmetic

For N=128 blocks of 128 rows, with F fetched blocks:

| Work | Full B scan | Intervals | Centroid + L1 |
|---|---:|---:|---:|
| Bound INT64 product/add terms | 0 | 16,384 | 16,640 |
| Bound floor divisions by 512 | 0 | 256 | 256 |
| Bound sign selections | 0 | 16,384 | 0 |
| Query norm work | 0 | 0 | 128 abs, 126 max comparisons |
| INT4×INT16 dot MACs | 2,097,152 | 16,384×F | 16,384×F |
| Row INT64 scale products and floors (each) | 32,768 | 256×F | 256×F |
| Row score comparisons | 16,384 | 128×F | 128×F |

Both skip arms also initialize/write 128 INT64 bounds, make 127 max-bound
comparisons to choose the first block, and visit 127 other blocks with a
score/tie certificate test. Lexicographic tie checks and address/loop arithmetic
are additional work. `evaluation.json` records exact term counts and fetched
rows for every query. A contributes 65,536 dot MACs, 1,024 scale products/floors,
512 float quantizations and 128 rank requantizations to every complete-head arm.

INT64 products on the host cannot be priced as one VR4300 or RSP instruction.
No cycle conversion or bus-overlap percentage is assigned. Bound metadata is
precomputed offline: read the entire B once, form 128×V effective integer
weights, and perform coordinate reductions. Centroid construction additionally
forms the rounded centers and per-row/group L1 radii. Load-time hash checking
and metadata recomputation also read all factors. They are amortized setup,
excluded from per-token timing, and unsuitable as a per-token shortcut.

## Proposed live scratch (not a measured allocation trace)

At 16K and B=128:

| Live object | Intervals bytes | Centroid + L1 bytes |
|---|---:|---:|
| Rank INT16 vector | 256 | 256 |
| Rank sums, rounded to 16 | 16 | 16 |
| Upper-bound array, 128×INT64 | 1,024 | 1,024 |
| Debug skipped-block flags (prototype keeps them) | 128 | 128 |
| One streamed metadata record | 1,024 | 528 |
| One factor block (two code and two scale segments) | 8,256 | 8,256 |
| Proposed 32-row Q6 output tile | 128 | 128 |
| Scalar/descriptor reserve, includes 4-byte first-block index | 128 | 128 |
| Total, one factor buffer | **10,960** | **10,464** |
| Total, two factor buffers | **19,216** | **18,720** |

The output tile is for a possible RSP port; the current C path reduces one row
at a time. The scalar reserve is a planning allowance, not compiler stack
measurement. A resident metadata option replaces the streaming-record allowance
with the whole metadata packet. It does not cost zero memory.

If retaining A and complete-head inputs concurrently, add 33,024 bytes of A,
2,048 hidden FP32 bytes, 1,024 quantized-hidden bytes, 32 hidden-sum bytes, and
512 rank FP32 bytes: **36,640 extra bytes** before code, stack, allocator/cache
padding and integration state. These objects may be scheduled for reuse, which
needs an actual lifetime map. The host validation program also holds full
factors, decoded weights, metadata and full-logit oracles; its Python process
RSS is not an N64 allocation result.

## Fallback and measured decision

Natural and forced full-scan fallback retain the already-read metadata and
bound-work cost. No block is fetched twice. For observed random 16K weights and
the 8K trained-head 128-row experiment, the traffic-saving claim is retired.
The default production recommendation remains the original full scan with no
metadata. All 192 trained-head scheme/block/query combinations lose cold bytes;
there is no trained-head candidate warranting a physical microbenchmark packet.

Reopen the decision only with a compatible frozen 16K trained export and its
declared integer ABI, then repeat the same two schemes on identical authorized
hidden fixtures. If total bytes become lower after metadata/alignment, a Lead
can prepare a separately authorized physical benchmark whose timed boundary is
hidden input through final argmax, including A, rank requantization, all bounds,
ordering, PI/SP-DMA, cache maintenance and fallback. Physical timing must decide
whether saved traffic pays for the bound work. No such run or device action is
authorized or executed by this task.
