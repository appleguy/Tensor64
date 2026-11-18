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

## Startup, full-prompt prefill and first output

The pinned bank and held source imply **seven successful bank reads before
`SMOL_INIT`** (header, directory, FP32 params and four prompt records):
545,776 requested bytes, or 548,864 nominal raw-sector bytes over 73
commands. For the selected prompt index 1, the only additional bank read
between that marker and `SMOL_PROMPT` is a **308-byte prompt record**; its
raw-SD equivalent crosses a sector boundary (1,024 bytes, one command).
That boundary is narrow enough to distinguish a future marker loss from
a failure during first embedding/body GEMV. It does not diagnose the
earlier Ares exit or establish that USB carried every marker.

| Prompt | Positions | Prefill bank payload B | Nominal SD bytes / commands | Padded body MACs |
|---|---:|---:|---:|---:|
| Held cap 1 (any of four) | 1 | 103,071,744 | 103,199,232 / 12,849 | 74,317,824 |
| Index 0, full | 17 | 112,508,928 | 112,644,608 / 14,017 | 1,263,403,008 |
| Index 1, full | 14 | 110,739,456 | 110,873,600 / 13,798 | 1,040,449,536 |
| Index 2, full | 19 | 113,688,576 | 113,825,280 / 14,163 | 1,412,038,656 |
| Index 3, full | 15 | 111,329,280 | 111,463,936 / 13,871 | 1,114,767,360 |

Prefill reads one whole embedding slab per prompt ID (even repeated IDs),
streams each body slab once for the whole batch, and scores the final
position through the full tied head (16,777,216 additional padded MACs in
every row). Do not multiply steady-state read traffic by prompt length to
guess first-token cost; index 1 full prefill uses 7.4% more SD bytes but
11.6x the padded matrix MACs, including head, versus cap 1.

The table stops before decoded token-piece lookup. That lookup requests
8 bytes for the offset pair and, only for a nonempty displayed piece,
an additional 16/32/48 bytes rounded up as the source requires. The
aggregate histogram over all 32,768 IDs shows 1–2 commands, requesting
512–2,048 nominal raw-sector bytes per output piece. No winner is assumed.
TestFS numbers are bank API requests only, not actual DFS/PI traffic.
See `codesign/event_sim/falcon_w8_prefill_receipt.json`; no ROM build,
new Ares diagnosis, test launch, or hardware timing estimate.

## Native archive: read-wrapper time is not a DMA rate

Both SHA-pinned native logs reach their 128-token terminal at context
192 with prompt index 1 capped to one token. Each has 14 decode profile
rows (1, 2, then every tenth step through 120). All rows, including the
one-token prefill, report **103,071,744 requested bank bytes**, not the
raw-SD sector count above. That is a counter scope check, not a device
measurement or new invocation attestation.

| Native log | Read wrapper / decode total, median (sample range) | Median decode total, nominal shim seconds |
|---|---:|---:|
| host | 98.10% (95.68–98.40%) | 1.564 |
| host-q15 | 98.64% (95.87–99.10%) | 2.378 |

In the pinned source, native bank reads are synchronous stdio
(`dfs_seek`/`dfs_read` map to `fseek`/`fread`). The logged
`dma_ticks` bracket measures the read wrapper, including any wait in
that path, not a transfer engine or bytes reaching physical media.
On every sampled step, **forward + head = total**. Both phases include
reads; adding the wrapper ticks or the head a second time double-counts.
Total minus wrapper is time outside that bracket, not isolated GEMV.
The shim scales `CLOCK_MONOTONIC` to nominal 46.875 MHz and returns
32 bits. Its intermediate unsigned multiply can wrap at roughly
393,531 seconds of monotonic time, independently of the normal
32-bit tick rollover. The archives have no independent clock or
uptime receipt. These are recorded proportions and nominal durations,
not calibrated host elapsed times; the differing runs do not isolate a
quantizer effect.

Do not use this pair to price SD, PI, Tick or context-64 Ares. For a
separately admitted physical timing run, retain elapsed wall, inclusive
forward/head and read-wrapper brackets, and independent byte/transfer
completion counters for the actual transport. Track overlap before
summing phases. This archive does not advance the held SRAM parity gate.

Replay `python3 -m codesign.event_sim.audit_falcon_w8_native_timing RESULTS_ROOT`
where the root contains `host/native.stderr` and `host-q15/native.stderr`.
See the [checked receipt](../../codesign/event_sim/falcon_w8_native_timing_receipt.json).

## Accepted full-prompt Ares: six guest traffic rows reconcile

The later [accepted TestFS run](../../benchmarks/n64/falcon_w8/ares-full-prompt-parity.json)
used all 14 IDs at bank prompt index 1 and matched the independent C
sampler on all 32 output IDs and CRCs. A read-only audit of its independently
pinned SRAM and oracle now checks both byte counters at **every emitted
profile sample**. No new model or emulator execution was needed.

| Sampled window | Guest bank API bytes | Guest sector-rounded DFS request bytes |
|---|---:|---:|
| 14-ID prefill (once) | 110,739,456 | 110,873,600 |
| Steps 1, 2, 10, 20, 30 (each) | 103,071,744 | 103,199,232 |

All six rows exactly match the source/bank request accounting above.
These counters stop before output token-piece reads and exclude startup
and UI. In this ROM, the misleadingly named `SD_PI_RAW` row comes from
the **DFS seek/read bracket**, not a cart command or physical SD transfer.
The retained guest counters obey `inner <= bank wrapper <= compute window`
and `forward + head = compute window`, and report zero charged RSP
ticks in these six rows. Do not add nested brackets or convert them into
hardware rate, Ares host elapsed time, or headroom versus 750 ms. The
match qualifies request-byte scope across one long prefill and five
steady samples, not full-run timing, command count or live raw-SD
verification. In a later admitted raw run, bind the distinct transport
marker and exact card/ROM/bank receipts before interpreting those fields.

Replay from the repo root:

```sh
p=/Volumes/NVM/Tensor64-Private/results/falcon-w8
c="$p/fullprompt-candidate-20261118/ares-headless-01"
python -m codesign.event_sim.audit_falcon_w8_testfs_traffic \
  "$p/bank/falcon-w8.bank" "$c/capture.sram" "$c/expected_32.txt" \
  benchmarks/n64/falcon_w8/ares-full-prompt-parity.json
```

[Machine receipt](../../codesign/event_sim/falcon_w8_testfs_traffic_receipt.json).

### Current 16-byte-aligned read plan, before raw admission

A host-only calculator now invokes the linked decoder's C chunk planner
on every matrix/embedding request from the pinned bank. It uses the
actual 16-byte destination rule, rather than the older 8-byte model.
For the aligned **default full-slab** baseline, that rule changes none
of the historical raw aggregate totals; all 32 possible embedding slabs
give identical aggregate geometry. The host model also independently
reproduces the six retained TestFS payload and rounded-read counts.

| Window | Raw command calls | TestFS DFS read calls (modeled) | Rounded bytes in either mode | Raw payload via bounce copy |
|---|---:|---:|---:|---:|
| 14-ID prefill | 13,798 | 13,774 | 110,873,600 | 2,146,304 B |
| One steady step | 12,849 | 12,825 | 103,199,232 | 2,039,808 B |

The raw branch can split a trailing partial sector from aligned direct
payload; TestFS always uses the bounce/DFS path and can group some of
those sectors into the prior request. Thus equal sector bytes do not
imply equal command counts or service times. Direct raw payload accounts
for 108,593,152 B at prefill and 101,031,936 B per steady step. Neither
mode accounts here for startup, output text reads, error/retry behavior,
or physical PI/cache performance. This is not the optional gather
variant and does not modify either ROM or the live admission path.

Replay from the repo root with
`python -m codesign.event_sim.audit_falcon_w8_read_plan BANK`.
[Machine receipt](../../codesign/event_sim/falcon_w8_read_plan_receipt.json).

### Exact signed bit-width packing is not a useful W8 transport path

The pinned bank's 90,996,736 true signed codes round-tripped bit-exactly
in host-packed blocks of 32. Of 2,319,360 body blocks, **2,319,296 need
the full 8 bits** and 64 fit in 1 bit; every other body width is empty.
Of 524,288 tied-head blocks, 23,877 fit in 7 bits and the rest need 8.
The payload saves just **97,300 bytes (0.107%)** even with free width
signaling. A single optimistic dense 3-bit width tag per block grows
the code representation to 91,965,804 B before scales, alignment,
indices or rereads. At the existing 19.468 MB/s PI reference and with
all 8 MiB of RDRAM granted to these codes, it still misses the 750 ms
transport budget by 68,976,196 B. This is a scenario, not a measured
rate or an impossibility result for other codecs. Do not spend an RSP
or ROM slot on signed min-width packing; there is no transport benefit
large enough to justify a decoder. This does not change the W8 quality
baseline or give permission to use lower-bit approximations in its
exact-parity path.

Replay: `python -m codesign.rdram_placer.audit_falcon_w8_signed_width BANK`.
[Machine receipt](../../codesign/rdram_placer/falcon_w8_signed_width_receipt.json).
No replacement bank, ROM execution or physical action.

## Tick request ledger through all 32 displayed tokens

The offline [trajectory receipt](../../codesign/event_sim/falcon_w8_trajectory_tick_receipt.json)
uses the pinned C-sampler ID/CRC tape and applies the current C read planner
to the original bank. For steady row `i`, it uses row `i-1`'s output ID for
the embedding slab, but row `i`'s output ID for the display lookup.
Candidate raw and cadence ROM identities are listed; no raw ROM ran.

Across the 14-ID prefill plus 31 steady rows, nominal compute issues
412,117 raw requests for **3,310,049,792 sector bytes**. The 32 display
lookups add 64 requests and **34,304 sector bytes** (29 × 1,024 B and
3 × 1,536 B). The resulting **156 useful piece bytes** also agree with the
retained TestFS text receipt; TestFS does not validate the raw sector or
command counts. Neither ROM's tokenizer-to-cart startup or display/status
CPU cost is in these counts.

Do not attribute unexplained cadence ticks to output lookup or treat this
ledger as a speed measurement. It makes the display correction explicit
when comparing future raw counters and shows why display caching is not
a 750 ms/token transport strategy. The request service, CPU/PI overlap and
independent wall clock remain unpriced. Replay with
`python -m codesign.event_sim.falcon_w8_trajectory_tick BANK EXPECTED_32`.

### Ordered command trace for Tick calibration

The host C chunk planner now emits each raw request in nominal ROM
order: embedding, forward body, head, then display. The CSV includes
the original logical-read ordinal so a Tick consumer can distinguish
subcommands of one blocking read. All 32 windows reconcile to the pinned
aggregate trajectory and each read reconciles to the driver's direct/
bounce and sector counts. The CSV SHA and per-window, per-phase command
size distributions are in the
[command receipt](../../codesign/event_sim/falcon_w8_command_tick_receipt.json).

For the first steady window, **12,576 of 12,851 requests** are already
16 sectors and carry **103,022,592 of 103,200,256 requested bytes**.
The 275 smaller requests are only 0.17% of bytes. For service calibration,
prioritize the full-size direct and bounce groups and validate their
distinct overhead; removing only the short requests is not a material
byte-traffic lever. This does not estimate latency, physical retries,
overlap, or the stock PI/SD service curves. It assumes the exact scalar
baseline and does not represent another staging mode or tokenizer startup.

Replay with `python -m codesign.event_sim.falcon_w8_command_tick BANK
EXPECTED_32 [--csv NEW_PRIVATE_FILE]`. The receipt is a source-planned
schedule, not a hardware observation. No ROM was launched.

### Matched full-size service cases (offline)

The [case receipt](../../codesign/event_sim/falcon_w8_calibration_cases_receipt.json)
selects **16** exact 16-sector occurrences from the first steady window:
early/middle/late in each embedding, body and head branch where present
(the embedding has only one full-size bounced occurrence). Every
case pins both full-sector and useful-byte CRCs from the exact bank.
Hold the LBA, extent and warm-up fixed between direct scratch and
bounce wrapper arms; alternate AB/BA and time the cart call and entire
wrapper separately. Check both CRCs outside the timed brackets. An
aligned scratch control for a partial payload is not a legal direct
delivery to the original caller. Preserve the nominal PI tuple
`(5,4,15,0)` and report profiling/USB/sampling overhead separately.

Historical physical SD probes cover 1/2/4/8/32 random sectors under
`(5,5,15,1)` and different locality, so they cannot fill the dominant
16-sector class. Likewise the raw-bank SHA precheck proves extent
contents, not timing. The cases are an offline measurement contract,
not authorization to run the probe. A later admitted run needs
repeated contiguous-order tests and independent wall time for
whole-token validation; these samples alone cannot validate Tick.

Replay with `python -m codesign.event_sim.falcon_w8_calibration_cases
BANK ORDERED_COMMAND_CSV`.

### Read-only SD16 calibration ROM — built, not booted

`benchmarks/n64/falcon_w8_sd_service` builds a separate ROM from the pinned
receipt, not from the lane 957 workspace. The **16** cases consist of one
embedding bounce case plus three cases in each of the other five phase/branch
groups. Each case has four paired rounds (direct/bounce, bounce/direct,
direct/bounce, bounce/direct), **128 timed arms** in total. Every arm gets the
same-LBA primer; USB rows are emitted only after the batch. The probe preserves
the decoder's SD initialization and PI tuple and checks the tuple before and
after measured reads. It records cart-only Count, decoder-compatible raw Count
(including direct pre-DMA writeback), and wrapper Count (also including
invalidation and useful-byte copy if bounced). Both CRCs are checked outside the
timed intervals; the host auditor rejects any failed, incomplete, reordered or
wrong-bank capture. The transport control uses aligned scratch, not the decoder's
actual caller address. Invalidation, CRC inspection, and batch ordering affect
cache/card state differently from a real stream. Instrumentation cost is not
subtracted.

An isolated native-toolchain build produced ROM SHA-256
`58b10621c808376e09d4d6f99cb1c5d010ddf1107f70a3ca3a18d24c11fe0abb` at
`Tensor64-Private/results/falcon-w8/sd-service.yuenqd/falcon_w8_sd_service.z64`.
Build with `N64_INST` and the toolchain `bin` on `PATH`, using `make all` from
an isolated source copy and `PLAN=/absolute/path/to/falcon_w8_calibration_cases_receipt.json`.
Offline capture tests use synthetic ticks and cannot support any latency claim.
No device access, candidate retry, or physical result. Before using samples
to price Tick, require an admitted measured capture with pinned bank and ROM,
then separate contiguous-stream and held-out whole-token validation.

### Exact-order stream calibration and transport holdout

The [replay receipt](../../codesign/event_sim/falcon_w8_stream_replay_receipt.json)
censuses all 32 nominal windows and fixes four calibration sequences from
window 1: embedding → body (231 calls), steady body (213), body → head (201),
and head → display (75). Each starts and ends on real logical read boundaries.
The command-row SHA-256 and separate ordered sector/useful CRCs bind the
replays to the exact trace and bank. Repeated sectors count each time they are
requested; the useful-byte CRC follows the copy slice rather than silently
deduplicating or retaining discarded padding.

Hold out the last decode window (index 31): **12,851 calls / 103,200,256
requested bytes**. Of 12,850 between-call transitions, **12,600 are
LBA-adjacent within the same logical read**; at logical read boundaries,
**246 repeat the trailing sector**, two jump forward, and two rewind or
overlap more deeply. This is why neither independent random reads nor a
synthetic uninterrupted scan is a substitute for the real command stream.
The holdout shares 11,309 distinct LBAs with calibration; it is disjoint by
command occurrence, not content. Do not select a different holdout after
looking at observed timings.

Replay: `python -m codesign.event_sim.falcon_w8_stream_replay BANK ORDERED_CSV`.
An ordered, read-only replay would preserve requested geometry but not CPU
compute gaps, cache/card history, or retries. Treat it as a transport
holdout only. End-to-end Tick calibration still requires separate measured
timestamps from a parity-passing, attributed whole-token run. No device
was used to produce this receipt.

### Exact-order SD replay specimen — cross-built, not booted

`benchmarks/n64/falcon_w8_sd_replay` consumes the pinned indexed trace and
stream receipt above. The generator rechecks the full trace hash and each
slice hash; the linked specimen contains the four calibration slices and
the complete **12,851-command** last-window transport holdout, **13,571
commands** total. It uses the original requested LBA/size/order/direct flag
and useful subrange. Raw Count includes direct pre-DMA writeback and the
cart call; wrapper Count also includes invalidation and bounced copy.
These are *sums of per-command brackets*, not elapsed token wall time.
The probe does not emulate the decoder's evolving destination addresses,
compute gaps, or interaction with cartridge display reads. All runs use
the fixed nominal PI tuple, with no per-command USB logging. A separate
ordered integrity pass checks both expected concatenated CRCs, so CRC
computation does not disturb the timed stream; that second pass does not
prove that every byte in the timed pass was independently checked.

Cross-built read-only ROM SHA-256:
`fe696fe3cb8a47134e305fa472d9653b396492f4698e13221fb68bd3563687f7`,
retained under private Falcon results `sd-replay.pMod86/`.
Use the libdragon environment in the [Falcon runbook](../../benchmarks/n64/falcon_w8/RUN.md),
an isolated copy of the specimen sources and
`make all PLAN=ABS_STREAM_RECEIPT TRACE=ABS_READ_INDEXED_CSV`.
The generated header reproduced byte-for-byte. The capture auditor
`audit_capture.py LOG PLAN` fails closed on missing terminal success,
wrong plan, timing order, incomplete/reordered slices or mismatched CRCs.
No capture is independently attested by that parser alone. The holdout
stays excluded from calibration fitting and cannot replace separate
parity-passing end-to-end cadence and stage attribution. No emulator,
console, flash, or lane 957 action.

### What the frozen transport calibration can identify

Audited the four calibration slices as an explicit design matrix;
the final decode window is never used in the fit. A command-count-only
model and a command-plus-bytes model both produce stable *aggregate*
holdout predictions in a proportional-command perturbation screen.
Do not read the latter coefficients as separately measured setup and
bandwidth: with bytes in 8,192-byte units its design condition number
is **448**. Adding one cost per logical read boundary gives a
**5.51×** worst-case relative prediction error multiplier around
proportional-command timing, e.g. independent signed 1% slice errors
can imply ±5.51% predicted-holdout error even before model misspecification.

Adding an additional short-request indicator to that boundary model
is not merely noisy: the four-row calibration design has rank **3**
for four parameters. Every calibration row satisfies
`24 × short = 32 × (commands − requested_bytes/8192) − 9 × boundaries`.
It would imply **244** short commands in the holdout, which has **275**;
the expanded model has no unique holdout prediction from those rows.
When a capture is available, report the two simple calibration-only
forecasts and their genuine holdout errors; a negative cost coefficient
is a warning, not a physically interpreted rate. Do not promote the
larger fit or tune the calibration on the held-out window. If additive
causal rates are needed, gather separate independently varied command
counts, short-request lengths and read boundaries at the same card/PI
settings, with replicates, not more repeats of the same collinear slices.

The exact baseline holdout would need **137.60 MB/s** of transport
or no more than **58.36 μs per command on average** if transport alone
were allowed the full 750 ms. The current path blocks on these reads;
this is only the arithmetic requirement, not measured throughput,
a deadline pass, or a lower bound for a future overlapped architecture.
Do not reprice Tick from this offline receipt.

Replay with `python -m codesign.event_sim.audit_falcon_w8_transport_identifiability PLAN [--log CAPTURE]`.
The [offline receipt](../../codesign/event_sim/falcon_w8_transport_identifiability_receipt.json)
does not contain physical timings. Optional log parsing applies the
existing terminal/CRC verifier; it cannot attest physical provenance,
same-boot decoder equivalence or end-to-end time by itself.

#### Supplemental full-rank transport calibration (offline build)

The [contrast plan](../../codesign/event_sim/falcon_w8_calibration_contrasts_receipt.json)
preserves the original four calibration records and entire final transport
holdout. It adds 417 commands (3,357,696 requested bytes) from four earlier
windows, using complete ordered logical reads. Selection maximizes the
smallest singular value greedily on command-normalized rows, without
looking at holdout geometry or timing. The records bind exact ordered
command hashes and two CRCs per part. The expanded calibration and
holdout share 13,471 unique LBAs: this is an occurrence holdout, not a
disjoint address or media-content test.

The [offline audit](../../codesign/event_sim/falcon_w8_calibration_contrast_identifiability_receipt.json)
is rank **4/4**, but its command-normalized condition number of **4,173**
still rules out treating fitted coefficients as reliable causal costs.
Under a bounded relative per-slice timing perturbation around a
per-command baseline, the four-term aggregate holdout error bound is
**2.38×** the assumed perturbation. Neither number is a measured error.
Keep the simple models primary and report the larger model only as a
sensitivity comparison; retain and report the single whole-window
holdout without refitting on it. Replicates and a separate end-to-end
decoder capture remain necessary.

The host cross-build produced an unexecuted nine-part read-only ROM at
`/Volumes/Vault/Agentic/Tensor64/results/falcon-w8/sd-replay-contrast.VqGNZt/falcon_w8_sd_replay.z64`,
SHA-256 `a819eb80cd5df395f2044194a149d82294b87a8bc3415d82985a25972121e7ba`.
The generated plan matched the compiler input byte-for-byte. This is
not console timing or permission to run, flash, or restart lane 957.
