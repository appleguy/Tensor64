# SC64 profiler: lossless 4 KiB capture accounting

**Status:** RTL/decoder/host simulation only. The actual FPGA build source is
`/Volumes/NVM/Tensor64-Private/working/sc64_fpga_profiler_v1/src_prof_tap/fw/rtl/n64/n64_profiler.sv`.
This directory mirrors that source for a reviewable Tensor64 commit. The
hardware image `4d450c6e` does **not** contain this change. Do not flash.

## Wire protocol

The legacy mode is unchanged: write 1 to status/control 0x00, read up to
four version-1 (header 0x0001) records of 16 halfwords. It can lose windows
while serializing or after the four-slot buffer fills. Register 0x08 is the
number of lost windows.

New capture-wide mode: arm with 5 (bits 0 and 2) after the PI bus is idle,
perform the transfer, then disarm with 2 once no window remains active.
The block counts **all nonempty ALEL..end_op windows** in 32-bit `seq`,
counts 16-bit strobe bytes in the existing 32-bit byte_count register,
retains the first-strobe/last-strobe 64-bit ticks and first window's address,
and ORs wait/failure flags. No per-window serialization occurs until disarm,
so there is no 16-clock capture blind spot. A single schema-2 summary record
(header 0x0002) becomes available 16 clocks later. Words 2-3 are
`window_count` (not raw-mode sequence); 4-7 first tick; 8-11 last tick;
12-13 first address; 14-15 total bytes. The other MMIO counters and the
host record width are unchanged. The summary is **lossless for aggregate
window count, total bytes and span**, not a lossless per-window timestamp
trace. Re-arm from idle resets summary state. This mode assumes the host
does not re-arm or disarm until its requested traffic is finished.

## Physical observation and limits

Prior 4 KiB captures report four raw 512-byte records with `sequence`
0,2,4,6, starting at 0x10210000, 0x10210400, 0x10210800 and
0x10210c00, plus four lost windows: **8 x 512 bytes = 4096 bytes**.
A 64 KiB run reports `loss=124`, precisely 128 x 512 bytes less
four captured windows. These establish the observed 512-byte partition
under the measured PI protocol, not a universal hardware guarantee.
The current 4 KiB capture reports `records=5,loss=5`; the record count
read is demonstrably unreliable (64 KiB reads `records=124` on a four-slot
image, always equal to `loss`). Its fifth loss may include additional
armed-time traffic, but the capture was aborted before records could
prove individual windows. The timed DMA was 37,151 ticks at
46.875 MHz = about 792.6 us; the first-to-last-loss span alone is 105,423
100-MHz clocks = 1,054.23 us, longer than that DMA timing. The profiler is
armed across additional host and cart activity. The RTL starts a window on
`alel_op` when its decoded port is MEM and ends on `end_op`; it does
**not** divide 4 KiB into fixed-size windows. Individual window addresses,
lengths and strobe rates are unknowable from this failed capture.

The historical `records == loss` observation is not yet explained.
A [directed host test](paired_mmio_rtl_receipt.json) does **not** reproduce
the adjacent-halfword alias in the retained C1 or SD-safe T5 RTL. It
exercises paired PI strobes on the real PI controller, FIFO and profiler,
not a direct profiler-module read. An alias is still possible on the
routed device, via CPU/PI access timing, or on a different historical
image; the host test does not identify the cause.

In summary mode, the new host probe expects **one schema-2 record**
after a completed disarm, ignores the unreliable raw count, and checks
the record header, window_count and 4096 total bytes. No value is blindly
clamped for the old raw-record mode.

## Host-only tests

Run `bash benchmarks/n64/sc64_profiler_probe/fpga/verify_profiler_summary.sh`
in this branch. The directed test checks both the physically observed **8 x 512-byte**
partition and a denser synthetic **10-window** burst (8 x 410 plus 2 x
408 bytes), each with 2,048 16-bit strobes, 4,096 aggregate bytes,
zero loss, one summary record and complete 16-word readout.
The private `fw/rtl/n64/verify_profiler_trim.sh` additionally runs the
304-cycle PI hookup equivalence test. Passing simulation does not replace
a fresh Diamond place/route/TRACE timing gate or approval to power-cycle,
build/flash, and physically capture.


### Paired MMIO isolation test (host only)

From 128 separated two-strobe ROM windows, both four-slot profilers
produced four retained records and 124 losses without forcing state. The
aligned CPU-word emulation at `1fff0104` returned `1234_0004`
(captured start-address sentinel and records), and `1fff0108` returned
`007c_0000` (loss low and high), across 64 low/high width combinations at
each of five phases per source. The stock config and lock controls also
passed. For both sources a negative control rewiring profiler read
address 06 to 08 reports `1234_007c` and is rejected. This distinguishes
the claimed alias from a good run. Only the bidirectional pad interface
is split in scratch for the simulator; the test bench resolves pad drives.
The test drives a synthetic 100 MHz fabric clock and stub memory/config
responses. It neither models pad/SDF timing nor executes guest MMIO.

Reproduce with `python3 audit_paired_mmio.py C1_FW_RTL SD_SAFE_T5_FW_RTL`
from this directory, using the input digests in the receipt. The
next admitted hardware discriminator is to emit the **uninterpreted
32-bit** words at `1fff0104` and `1fff0108`, the selected data
sentinel, and status (after disarm/post-write drain), with a known
four-record/non-four-loss fixture on a positively identified image.
Keep the failure-vs-restored stock control, output-byte checks and
independent owner flash gate; do not reflash to collect this evidence
without separate admission. No hardware was accessed by this audit.
