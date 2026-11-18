# Falcon W8: held candidate traffic versus Tick format price

Read-only source/bank reconciliation for b-5fbif.19 and b-jmxjy. Source:
paused W8 branch at `440b13f84` and its explicit `falcon_w8` target
(`FALCON_PIN_SLABS=0`, full head, no shortlist). Bank manifest pins SHA-256
`ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1`.
No build, guest run, or device access.

## Steady decode, one input token

Parse the 217 big-endian directory entries at offset 256. For each requested
slab with offset `o` and payload `n`, the current SD backend issues
`ceil(((o % 512) + n)/512)*512` raw bytes. The cap on sectors per request
splits reads but does not change this total. Requests for neighboring slabs
are separate (so the shared boundary sector can be read twice). This is
nominal traffic with no retries; it excludes the startup directory, tokenizer,
parameters and prompt reads, and does not model batched prefill.

| Read | Slabs | Payload B | Requested sector B |
|---|---:|---:|---:|
| 24-layer body | 216 | 83,607,552 | 83,718,144 |
| Full tied vocab head | 32 | 18,874,368 | 18,890,752 |
| Input token embedding (one additional head slab) | 1 | 589,824 | 590,336 |
| **Total** | **249** | **103,071,744** | **103,199,232** |

The body serializer pads rows to multiples of 32. Every 32-code group stores
four metadata bytes, including the row-scale halfword. Even though the
head's quantizer is per-row, the stored head repeats its metadata per group
and input embedding fetches the entire 1,024-row slab. The sector traffic is
distinct from both the 103,346,176-byte padded bank and the abstract
95,966,336-byte matrix plan in `tick_falcon.py`. The 7,232,896-byte gap
versus the abstract plan includes storage layout, the per-token embedding
read and repeat boundary sectors.

## Timing implication

The candidate invokes synchronous `sd_rom_read` and scalar CPU
`falcon_w8_gemv` on each slab; it is not the Tick format model's overlapped
PI/SP-DMA/RSP dataflow. Ares TestFS substitutes DFS reads for raw SD but
does not change the scalar GEMV path. The directory implies 91,095,040
scalar matrix MACs per token (padded dimensions; excluding embedding decode).
At the historical 19.468 MB/s **PI** reference rate, the candidate's sector
byte count would take about 5.30 s for transfer alone. That is a rate
conversion, not a measured SD lower bound or a decoder prediction.
The corrected 5,693.43 ms/token figure is still an abstract format comparison,
not the retained ROM runtime. It does not explain the Ares exit.

After owner release, a bounded first-token diagnostic should distinguish
embedding read, first body slab read, first scalar GEMV, body completion,
and full head/CRC completion. Compare raw sector bytes separately from
requested payload bytes, and measure CPU GEMV and SD command/read time
separately before claiming end-to-end Tick timing or booking RSP overlap.
Do not change the port or arithmetic before establishing exact parity.

## Replayable unpriced source chronology

`python3 -m codesign.event_sim.falcon_w8_source_tick BANK --token 783`
produces 699 ordered semantic events for one representative steady
token (the embedding input selects its head slab). Each is unpriced.
The nominal raw-SD request loop issues **12,849** commands: 73 embedding,
10,440 body and 2,336 full head, with at most 16 sectors each. The copy
path accounts for **2,039,808 B** of bounce-to-slab memcpy (nominal 8-byte
slab alignment). The original byte/MAC totals reproduce exactly. The
[checked summary](../../codesign/event_sim/falcon_w8_source_tick_summary.json)
is not a trace. TestFS uses its own path and these copy counts do not
apply to it. The lowering does not price SD command waits from PI
throughput or infer RSP/SP-DMA/PI occupancy from the CPU chronology.
Use source event order and request counts to compare a later authorized
capture, not to extrapolate a measured s/token today.

### First-token checkpoints

Add `--summary --milestones` for counters **since the prior checkpoint**,
starting at entry to embedding (not at boot or SMOL_INIT). Indices are
zero-based source events, not timestamp samples. Verified against the pinned
bank for all 32 choices of embedding slab; the counters are invariant even
though the embedding LBA changes.

| Checkpoint (after operation) | Last event | Requested payload B | Raw-SD sector B | Raw-SD calls | Scalar MACs |
|---|---:|---:|---:|---:|---:|
| Embedding slab read | 0 | 589,824 | 590,336 | 73 | 0 |
| Embedding row decode and scale | 1 | 0 | 0 | 0 | 0 |
| First body slab read | 3 | 976,896 | 977,408 | 121 | 0 |
| First body scalar GEMV | 4 | 0 | 0 | 0 | 868,352 |
| Final layer residual | 601 | 82,630,656 | 82,740,736 | 10,319 | 73,449,472 |
| First head slab's greedy + CRC scan | 605 | 589,824 | 590,336 | 73 | 524,288 |
| Final head slab's greedy + CRC scan | 698 | 18,284,544 | 18,300,416 | 2,263 | 16,252,928 |

For the Ares TestFS candidate use the first three non-SD columns (checkpoint,
event, payload) and MAC counts. Payload is what the model requests, not DFS
or PI traffic. The read/GEMV split is important even on TestFS: already
1,566,720 requested bytes have completed before the first body GEMV can
begin, and the first head checkpoint is not the emitted token or final CRC.
These counters are a capture comparison reference only. Lane 957 remains
held; no build or guest attempt is authorized by this note.

## Offline fallback if an owned full-size staging buffer cannot fit

The immutable bank is group-major, not row-major: for each row tile,
gather `32 * tile_rows` code bytes per group into the code plane and
`4 * tile_rows` metadata bytes per group into the metadata plane. Cutting
the slab into contiguous byte ranges and invoking the existing GEMV on
each chunk would be incorrect. The tile is compatible with the existing
per-row group indexing, including scale halfwords and signed modulo
readout; keep the global row order and exact head scan/CRC order. The
offline layout check inverted the 256-row tiles back to the original
**102,481,920 bytes** (all body and head slabs, including padding). This
is byte equivalence, not a linked parity trace.

| Row cap | Max packed tile B | Body + full head raw sector B | Raw commands | Bounce copy B |
|---:|---:|---:|---:|---:|
| Full (1,696) | 976,896 | 102,608,896 | 12,776 | 2,031,616 |
| 1,024 | 589,824 | 103,284,736 | 14,192 | 10,092,544 |
| 512 | 442,368 | 106,553,344 | 19,840 | 39,976,960 |
| 256 | 221,184 | 113,303,552 | 32,832 | 98,697,216 |
| 32 | 27,648 | 182,190,080 | 177,920 | 102,481,920 |

At 1,024 rows, the packed staging requirement drops **387,072 B** for
**0.66% more sector bytes and 11.08% more commands**, before any
timing is measured. The smaller caps buy more memory at steep request
and copy cost. These are packed buffer sizes, not peak RDRAM: the model
assumes one aligned tile destination, an existing bounce path, no new
simultaneously live full-slab copy, no sector reuse, and excludes stack,
outputs, guards, and allocators. TestFS does not issue these raw-SD
commands.

An independent optimization is input-only embedding gather. Across
all 32,768 input rows, the exact original embedding bytes reconstruct
from 16 code fragments and 16 metadata fragments per token (576 B),
each wholly inside a sector for this bank. With no coalescing, this is
32 raw commands and 16,384 sector B, down from 73 and 590,336. It does
not reduce the later full head scan. Keep both changes out of the
baseline first-token diagnostic: try the full allocator-owned slab
first after authorization; reserve tiling for a measured memory shortfall,
and gather for a separate parity/performance change. No held guest was
built or run.

Replay with `python3 -m codesign.event_sim.falcon_w8_row_staging BANK`;
see the [checked aggregate](../../codesign/event_sim/falcon_w8_row_staging_receipt.json).
