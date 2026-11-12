# FPGA-profiler PI timeline, SFT-A T75 ROM on combined SC64 image 9ca3d066

Source: working/b-7bk-fpga-irq-run1 (guest_usb.log -> fpga_parsed.json, schema g3_fpga_unit_timeline_v1,
bitstream 4d450c6e867a). Run PASS 128/128 IDs+CRCs. Commit 9069c393 (interrupts off around arm/stop/read).

## What the profiler can see
Only PI cart->RDRAM DMA windows (<=4 records/arm, 2 captured per group, loss=2). It sees neither CPU, RSP nor SP-DMA,
so ms/unit for those three is NOT measurable with this profiler; the table below is the PI column only.
53 groups armed of 64 sampled tokens (11 skipped, 5 units: norm, rope, kvstore, act, head; embed = bad_capture on tok 0,12,..).

## PI windows per unit (median over windows)
| unit | windows | window duration ms | PI rate MB/s | window bytes seen |
|---|---|---|---|---|
| norm | 22 | 6.643 | 19.37 | 9,120 .. 66,976+ |
| rope | 22 | 6.651 | 19.36 | 24,480 .. 111,264+ |
| kvstore | 22 | 6.653 | 19.37 | 24,480 .. 111,264+ |
| act | 20 | 6.650 | 19.38 | 9,120 .. 126,624 |
| head | 20 | 6.628 | 19.18 | 36,896 .. 108,320 |

Window duration is ~6.6 ms regardless of unit: the captured window is a fixed-time slice of the continuous weight stream
(it spans a few back-to-back 64 KiB DMAs), not a per-unit event. PI rate 19.2-19.4 MB/s equals the raw fast-DOM1 ceiling
(19.16 MB/s, b-7bk.14 08:37), so PI is never stalled inside a captured window.

## Versus Tick
Tick prices PI service per token from byte counts at the same ceiling, so PI rate agrees (19.4 vs 19.16 MB/s, +1%, window
edge granularity). Per-unit CPU/RSP/SP ms cannot be checked from this data. Unarmed mean 785.16 ms/token (armed ROM, 64 tokens)
vs console 783.78 and Tick upper cadence 781.33.

## Not delivered
A true per-unit CPU/RSP/SP timeline needs profiler windows on SP/RSP DMA or software stage stamps; the PI-only RTL cannot produce it.
