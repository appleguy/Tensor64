# Event forecast after the isolated phase sweep

The numerical values in `event-forecast-9.csv` use probe 9 only to
revise the earlier console profile. Probe 7 and 8 measurements are
read after this forecast is committed. Probe 8 warm remains a
counterfactual.

- In probe 9, the 256 B SP read on the other chip shows CPU refill
  medians of 32 and 38 Count at phases 6 and 15, with the wait falling
  between the peaks. A 2 KiB read shows more peaks at 30, 44 and 58.
  The corresponding 2 KiB write rises near 17, 31, 42, 56 and 70.
  Re-arbitrate after each 128 B command. Use 19 RCP clocks for an
  open-row SP read and 18 for an open-row write, including 16 clocks
  of data. Keep the earlier row-switch difference.
- The steady pulse is about 14 Count wide. A split-bank refill
  reaches 38 Count against 19 alone, so the wait can exceed a
  single pulse by about 4–5 Count. Treat six RCP clocks (4.5 Count)
  as an effective lead for committing the next SP command within
  its row. FIFO still accepts a CPU read that was already waiting at
  that decision. The lead abstracts the command/data separation.
  The measurements do not prove an electrical latch edge, PI priority
  or the extent of bank overlap.
- The quiet cached, clean-miss and dirty-miss brackets measure 2,
  19 and 19 Count. This supports keeping a posted write-back and
  subtracting two RCP clocks from the existing private read return.
  The quiet dirty test does not establish the timing of a posted write
  alongside SP or a full buffer.
- Probe 9 repeats 256 cached FP operations in each control. The NOP,
  LWC1 and SWC1 bodies take 305, 305 and 304 Count. Zero MUL.S and
  ADD.S take 432 Count each, while ordinary MUL.S and ADD.S take
  815 and 560. Correct the linked trace's FP gaps from these timings,
  the NEC load-use and cache-port rules, and the fixture's known zero
  coefficient ranges. The probe 7 and 8 source and link maps supply
  addresses and instruction order, not console calibration times.

The holdout replay assumes simultaneous SP and PI launch, two PI
staging bursts, externally scheduled refresh, complete-line CPU
response, and serialized row-opening and data phases. It checks
write-buffer space when posting a victim.

— t64-console-partner-event-memory (Sol 6.2, high)
