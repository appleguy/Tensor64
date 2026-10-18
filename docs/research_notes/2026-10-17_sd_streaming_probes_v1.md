# SD, cart-SDRAM, and PI-streaming probe results

**Status:** three physical attempts were made on the SC64. All three stopped
before guest telemetry appeared. They establish a repeatable upload/startup
failure record, not SD, staging, PI, or RSP timing results.

## Physical attempt record

The host preflight identified the cartridge as SCv2. The receipts do not record
the cart PCB, FPGA image, or firmware revision. The runner uploaded each saved
ROM, attached a passive USB debug listener, and waited for the guest telemetry
flush marker before downloading SRAM. Each upload log says ROM upload completed
and Bootloader-to-ROM mode was selected, but also reports no response to AUX
Halt and Reboot messages. The guest USB log contains only 17 bytes,
**[Debug]: Started**; there are no guest boot, recovery, probe, or completion
lines. Every raw telemetry file is empty and every receipt has a null terminal
marker. The reset utility then reported success and verified the console
responsive.

| Probe | ROM build ID / SHA-256 | Attempt and probe design | Outcome |
|---|---|---|---|
| P-A | t64rom1:sdstream-pa-20261017v2 / 15263a73fc1298b9f48b51d18a9790537fb046b578998877e7b6d981b4835eb0 | 900-second listener; the ROM was configured for 2,000 random 512-byte reads per condition (isolated, RSP, PI, and RSP+PI) over a 1 GiB LBA span, plus an eight-read token-start burst per condition. | blocked; no SAVE_DMA_COMPLETE within 900 seconds; 0 raw rows; reset verified responsive. |
| P-B | t64rom1:sdstream-pb-20261017v2 / da835b9a37b0f551d0df5c10084e1864980df328801b7881a62e5a038b12ffa6 | 600-second listener; the ROM was configured to stage 1, 4, and 16 MiB from read-only SD into cart SDRAM at 0x11000000, verify by CRC/readback, and run RSP work concurrently. | blocked; no SAVE_DMA_COMPLETE within 600 seconds; 0 raw rows; reset verified responsive. |
| P-C | t64rom1:sdstream-pc-20261017v2 / fb7fb3138e582347625e3b938d5b129c34f24f0d0158c2b9b7b99c8eed94279a | 600-second listener; the ROM was configured for double-buffered 256 KiB–4 MiB cart-ROM PI DMA while an RSP GEMV workload ran, with source/destination CRC verification. | blocked; no SAVE_DMA_COMPLETE within 600 seconds; 0 raw rows; reset verified responsive. |

Run receipts, ROM copies, uploader logs, guest USB logs, and raw telemetry
files remain in the ignored local results tree:

- benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pa/20261017T215240.075285Z/
- benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pb/20261018T021520.508059Z/
- benchmarks/n64/results/physical-sc64/sd-streaming-20261017/pc/20261018T022601.890588Z/

P-B and P-C ran on 2026-10-18 UTC. All three probes wrote no data to the
microSD. P-B's only target-side write address was above the deployed ROM/DFS
image. Because no guest telemetry appeared, there is no evidence that the
probe bodies ran, that the configured conditions were reached, or that the
readback checks passed. The upload warnings and missing guest output are
correlated observations; they do not establish which stage prevented guest
startup.

The later GLM Full addendum is recorded in the [probe handoff](2026-10-17_sd_streaming_probes_handoff_v1.md).
Its P-A gate is one 4 KiB SD read mid-token for 1,000 tokens of the deployed
pipeline, passing only if added time is below 20 ms and there are zero FPGA
errors. The P-A ROM listed above implements the earlier 512-byte factorial
profile, so the later gate was not covered. The handoff's P-C gate is a dummy
1 MB PI transfer per token inside the deployed pipeline; it also was not
covered by the synthetic GEMV ROM.

## The earlier P-B 0x4000 failure

This source-level finding explains the prior P-B staging failure, not the
current three startup-blocked attempts. At the pinned official SummerCart64
revision a1e7996d2cbece686820a5c785029c68514f17b0, the configuration guide
sets ROM_WRITE_ENABLE default to 0 and states that ROM writes are disabled
in that state. In fw/rtl/n64/n64_pi.sv, the normal ROM SDRAM address range
selects a writable PI port only when n64_scb.rom_write_enabled is true;
otherwise writes are routed to PORT_NONE. See the [pinned configuration
documentation](https://github.com/Polprzewodnikowy/SummerCart64/blob/a1e7996d2cbece686820a5c785029c68514f17b0/docs/04_config_options.md#L58-L63)
and [PI RTL gate](https://github.com/Polprzewodnikowy/SummerCart64/blob/a1e7996d2cbece686820a5c785029c68514f17b0/fw/rtl/n64/n64_pi.sv#L241-L245).

The ROM used for P-B calls libdragon cart_init() before cart_card_rd_cart.
In libdragon trunk commit e356bf3f56f7afbf7e5246329562f145965cfdfc,
cart_init() dispatches to sc_init(), which writes config index 1
(ROM_WRITE_ENABLE) to 1 before returning. See the [pinned libdragon
implementation](https://github.com/DragonMinded/libdragon/blob/e356bf3f56f7afbf7e5246329562f145965cfdfc/src/libcart/cart.c#L258-L291)
and [sc_init()](https://github.com/DragonMinded/libdragon/blob/e356bf3f56f7afbf7e5246329562f145965cfdfc/src/libcart/cart.c#L1616-L1628).
That fixes the known configuration omission in the probe source. The latest
physical P-B receipt cannot confirm it took effect because no guest log or
telemetry was received.

## What the existing measurements allow us to derive

The reference deployed pipeline takes 433.41 ms/token (2.31 tokens/s,
MEASURED-PHYS, from the [Q1 briefing](2026-10-17_glm_full_bounded_prompt_v1.md)).
A 1.5-token/s floor allows 666.67 ms/token, leaving
**233.26 ms/token** for additional work. These budgets are arithmetic derived
from the existing physical baseline; they are not results from P-A, P-B, or
P-C.

### Two-tier Engram: SD tail lookups

The [existing isolated physical SD capture](2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md)
measured 0.797 ms mean and 0.838 ms
p99 for random 512-byte reads (6,000/6,000 succeeded); a random 4 KiB read
measured 1.517 ms mean and 1.791 ms p99. If eight cold Engram lookups require
eight serial 512-byte reads, their isolated mean is 6.38 ms/token, about 2.7%
of the 233.26 ms headroom. This is a conditional serial calculation: it does
not include concurrent PI/RSP/CPU traffic, and the per-read p99 must not be
multiplied into a token p99 without joint traces.

An older contention model used 5.260 ms per sector
([ANALYTIC/UNMEASURED projection](2026-10-16_engram_capacity_recommendation_v1.md)).
Eight such reads would
cost 42.08 ms/token, about 18.0% of headroom, but that figure is
ANALYTIC/UNMEASURED. P-A produced no data to validate either the contention
assumption or the updated 4 KiB mid-token gate.

### Streamed experts: cart-SDRAM to RDRAM PI traffic

The prior physical primitive is 14.76 MB/s at PI timing 5/7/15/1
([Q1 briefing](2026-10-17_glm_full_bounded_prompt_v1.md)). At that
rate, a decimal 1 MB transfer takes 67.75 ms in isolation. The simple
no-overlap ceiling from the 233.26 ms headroom is about **3.44 MB/token**.
Overlap could change the incremental token cost; P-C produced no timing or
RSP rows, so the new slowdown ratio and effective per-token streaming budget
remain unknown.

The [GLM Full addendum](2026-10-17_sd_streaming_probes_handoff_v1.md)
proposed a decision screen of at most 20 ms added per MB, with the older 56 ms
slab result as a rejection reference. Those are screening thresholds, not
measurements from these probes. At 20 ms/MB the
current 1.5-token/s headroom would allow 11.66 MB/token if that cost scaled
linearly. The older end-to-end slab result was +56 to +238 ms/token
([Q1 briefing](2026-10-17_glm_full_bounded_prompt_v1.md)); added to
433.41 ms/token, its low end is still 2.04 tokens/s while its high end is
671.41 ms/token (1.49 tokens/s). Thus the 56 ms reference alone does not
cross the 1.5-token/s arithmetic ceiling; its use as a design veto needs the
candidate's actual bytes/token and measured slowdown.

The built P-C ROM measured synthetic GEMV overlap, not a dummy 1 MB/token
transfer inside the deployed 433.41 ms/token pipeline. That addendum workload
remains unimplemented and unmeasured.

### Topic-level SD-to-cart-SDRAM swaps

P-B did not yield a staging rate, so no physical swap cost can be assigned.
For scale only, using the prior approximately 5.0 MB/s sequential SD-read
slope from the [physical SD capture](2026-10-11_physical_sd_pi_acceptance_and_engram_frontier.md)
as an ANALYTIC proxy (not as an SD-to-cart-SDRAM measurement), a swap would
cost:

| Staged amount | Proxy time at 5.0 MB/s | Headroom-equivalent tokens |
|---:|---:|---:|
| 1 MiB | 210 ms | 0.90 |
| 4 MiB | 839 ms | 3.60 |
| 16 MiB | 3.36 s | 14.39 |

These values use decimal MB/s and binary MiB sizes. A measured P-B staging
rate must replace the proxy before selecting a bank size. The probe uses the
synchronous cart_card_rd_cart() API, so it can test whether RSP work remains
active during a stage; it does not establish CPU overlap.

## Current ranking and next evidence

1. **Two-tier Engram tail** remains the best first candidate: the isolated
   mean-read arithmetic is small relative to headroom, but P-A has not measured
   the joint SD/PI/RSP condition.
2. **Topic swaps** remain plausible for persistent topics if actual staging
   speed and revisit intervals support the amortization. P-B supplied neither.
3. **Per-token expert streaming** has the most exposed continuous-transfer
   cost; prior slab runs range from safely inside to slightly outside the
   1.5-token/s ceiling. P-C supplied no candidate-specific delta.

This is a conditional ranking, not an architecture decision. The next physical
unit should first resolve the common ROM upload/startup symptom and verify
guest output on a small diagnostic path. Then rebuild the newer addendum
forms: one 4 KiB SD read mid-token for 1,000 deployed-pipeline tokens (P-A),
and one dummy 1 MB PI DMA per token on that same pipeline (P-C). Keep P-B
read-only on SD and retain its cart-SDRAM address/CRC checks. None of the
three blocked runs supports a claim that SD, staging, or PI streaming is slow
or fast on this console.
