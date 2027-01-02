# RSP wait forecast

[128-byte turns](event-forecast-128.csv) and the original
[256-byte turns](event-forecast.csv) use identical addresses, launch phase,
CPU costs, and machine numbers. Both cover every probe 7 and 8 case.
Probe 8 warm is a forecast only. The 128-byte variant gives other
requesters a FIFO opportunity between RI commands. The 256-byte variant
reserves two consecutive commands when they are inside one row. These are
two scenarios for bounding the result, with no guarantee the hardware
lies between them. 128 B is the protocol-grounded starting case, because
it assumes no RSP reservation across commands.

## Evidence used before scoring

- The [SGI RSP Programmer's Guide, DMA registers, pp. 96–98](https://ultra64.ca/files/documentation/silicon-graphics/SGI_Nintendo_64_RSP_Programmers_Guide.pdf#page=97)
  describes the *descriptor* length, line count and skip. The [RI packet
  decode](https://n64brew.dev/wiki/RDRAM_Interface) documents a 128 B
  *command* limit. These describe different boundaries and give no
  CPU-facing RSP grant length. The Nintendo/SGI
  [patent, Figs. 6A and 36](https://patents.google.com/patent/US6593929B2/en)
  shows common RAM arbitration without a retail grant schedule.
- The older clean observer float-free D-fill train incurs 16,481 Count
  over 1,024 fills with SP alone, or 343 ns per fill. Its SP train
  concurrently makes forward progress. This excludes a descriptor-sized
  lockout in that train, but does not resolve which packet boundaries
  admit CPU requests. The older I-fill train adds 13.7 Count (292 ns).
  In the same observer data, write-back falls between the frozen 128 and
  256 FIFO forecasts, uncached reads favor the 256 FIFO or PI-first
  forecasts, and the extra post-CPU recovery variants best explain fills
  alone. They fail across the three operations. The blind D check also
  misses when it adds SP wire time and lets a dirty write interrupt a
  two-command reservation. Use FIFO as the common baseline. There is no
  independent reason to add recovery or give PI, open rows or writes
  unconditional priority. See `probes/OBSERVER-{FORECAST,RESULT,D-RESULT}.md`
  and `probes/ICACHE-RESULT.md` in the older grounding work.
- Rambus separates request and payload in time. See the [1995 Rambus
  DRAM guide, request packet and delay register](https://ptacts.uspto.gov/ptacts/public-informations/petitions/1550898/download-documents?artifactId=NFuQUXdUyLymPGDyse1fPMNl3xIEGfRBrsKciPX_I63Rhb8eFIMM2wk#page=82)
  and [Concurrent RDRAM data sheet, pp. 6 and 24](https://www.ic72.com/pdf_file/r/12406.pdf#page=6).
  They permit thinking about independent-bank row preparation before a
  data turn. They give no overlap timing for the N64's RI. The older
  physical 79–89 ns same-bank read switch is an exposed delay in the
  isolated CPU control. Both forecasts conservatively keep it serialized.
  The data and request phases do not imply the independent buses from
  later Direct RDRAM.
- The [NEC VR4300 manual, §4.9](https://hack64.net/docs/VR43XX.pdf#page=120)
  documents a two-line write buffer. cache1 and the older observer
  write-back train support posted completion. Posting can hold up the
  core on buffer-full, a dependent read of the pending line or a drain.
  Its RDRAM data still occupies a turn and can delay other requests.
  The old runs do not resolve when an ordinary CPU refill or a posted
  write wins against the next SP command.

The discriminating missing measurement is the latency of one prepared
CPU D refill as its issue phase crosses one active SP read descriptor.
Use SP lengths 128, 256 and 2,048 B, with a warmed CPU row in another bank
and a same-bank control. Align phase to SP launch and record the CPU
return and final SP DMA-busy edge. A 128 B admission pattern and a two-
command hold make different wait curves. The bank control tests whether
row preparation overlaps the current data phase. A dirty-victim control
with the same schedule would expose any separate write priority. No new
console work is part of this pass.

Quiet score is modeled alone minus measured alone, divided by measured
alone. Added score subtracts each side's own alone time before comparing,
and uses measured alone as the denominator. It is in percentage points
of quiet time. The Ares in-cache value is listed separately from the cold
quiet model's refills. Score probe 7 first and probe 8 once, with no
changes to either forecast.

— Codex 01a2d4ba…0f99 (Sol 6.2, high)
