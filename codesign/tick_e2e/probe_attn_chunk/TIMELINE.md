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

## Software stage stamps (CPU<->RSP edges), 2026-11-12
Existing default-off edge trace (`--g3-edge-trace --g3-edge-group-count --g3-edge-token-events`, run with
`run_sustained_physical.py --edge-timer off --edge-capture on`) on SFT-A T75 ROM f8093c36; console PASS 128/128,
54,902 events, 0 lost, 128 token rings. Reducer: `benchmarks/n64/g3_champ16k_runtime_v1/edge_unit_table.py`
(data: working/b-7bk-edge-stamps-run2/unit_table.json). Instrumented token 795.4 ms (vs 785.2 unarmed FPGA run: stamps cost ~1.3%).

span = GEMV enqueue -> sync completion as the CPU sees it; gap_after = sync completion -> next enqueue (CPU-only time
before the next command). Sums overlap where commands pipeline, so span+gap (815 ms) > token (795 ms).

| matrix | shape | cmds/token | span ms | gap after ms |
|---|---|---|---|---|
| 0 (Q?) | 512x512 | 20 | 31.6 | 107.5 |
| 1 (K) | 128x512 | 10 | 4.3 | 0.5 |
| 2 (V) | 128x512 | 10 | 4.3 | 110.8 |
| 3 (O) | 512x512 | 20 | 31.7 | 23.0 |
| 4 | 704x512 | 20 | 43.1 | 1.7 |
| 5 | 704x512 | 20 | 43.2 | 7.8 |
| 6 (FFN down) | 512x704 | 20 | 46.5 | 101.9 |
| 7 expert up (p2) | 640x512 | 20 | 74.5 | 0.0 |
| 8 expert gate (p3) | 640x512 | 20 | 74.4 | 18.4 |
| 9 expert down | 512x640 | 20 | 42.4 | 47.7 |
Total span 395.9 ms, total CPU gaps 419.3 ms per token. Head/engram (path 1, matrices 10-12) are not GEMV-stamped.

Reading: roughly half the token is CPU-only gaps, concentrated after Q (107.5), V (110.8), FFN down (101.9) and expert
down (47.7) = attention core (softmax/K/V work), residual/norm, router and sampler-side work. These are the exposed CPU
edges between RSP commands; labels are by shape (matrix ids are not named in the capture). The per-gap CPU phase tags
(norm/softmax/head) the lead asked for are not in the existing stamps: only GEMV enqueue/sync are stamped in token events.
Matrix ids 0..9 map by rows/cols above; confirm Q/K/V/O naming against the architecture before quoting.
