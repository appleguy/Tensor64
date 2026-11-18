# Physical RSP weight-format microbench

## 2026-11-18 low-bit physical run

SC64 capture `/Volumes/NVM/Tensor64-Private/results/rsp_lowbit_formats/sc64_20261118T0512Z/capture.log` (ROM SHA-256 `c1c8642cf5f010a4dc8f89da8eaca1855cdf0cd67c9429995451314d175d963c`); emulator comparison `/Volumes/NVM/Tensor64-Private/results/rsp_lowbit_formats/ares_20261118T011142Z.log`. The first physical run found a PI fixture read error; the second passed after both cart-address normalization and post-DMA invalidation, so the individual cause is not established. All 15 PI rows and 12 overlap rows passed on the second run. The four older W4 kernels remain inexact.

| Variant | Exact on silicon | Silicon cycles/8 MAC | Ares cycles/8 MAC |
|---|---|---:|---:|
| w16 | yes | 1.427 | 1.429 |
| w8_lpv | yes | 1.426 | 1.428 |
| w8_luv | yes | 1.427 | 1.430 |
| w4_serial | no | 4.912 | 4.914 |
| w4_grouped | no | 2.788 | 2.790 |
| w4_swpipe | no | 3.076 | 3.075 |
| w4_dualfill | no | 3.289 | 3.288 |
| w4_bat | yes | 3.171 | 3.174 |
| w4_xd | yes | 1.583 | 1.572 |
| w2_xd | yes | 1.819 | 1.821 |
| w3_vcc | yes | 6.952 | 6.951 |
| t_vcc | yes | 7.083 | 7.081 |
| t5_bat | yes | 2.905 | 2.906 |
| w4_cmp | yes | 7.170 | 7.172 |
| w4_bfp | yes | 4.140 | 4.143 |

MPEG VMULQ, VMACQ, VRNDP, VRNDN and 16-bit variants matched the Ares oracle 6/6; silicon 1.061 RSP cycles/op, Ares 1.062. Silicon END reports pass=0 for the four known inexact kernels.

### TLUT silicon (incomplete and inexact)

Capture `/Volumes/NVM/Tensor64-Private/results/rdp_tlut_dequant_probe/sc64_20261118T0513Z/capture.log`. Four rows returned zero output, 16384/16384 mismatches each; the fifth crashed the RSP queue before END. The displayed rates are timed output-byte rates for failed operations, **not valid dequantization throughput**.

| Mode | Format | Exact | Raw output MB/s | out0 | want0 |
|---|---|---|---:|---|---|
| copy | ci8 | no | 427.1 | 00000000 | 982fb8b4 |
| copy | ci4 | no | 452.0 | 00000000 | 92a0308a |
| 1cycle | ci8 | no | 192.8 | 00000000 | 982fb8b4 |
| 1cycle | ci4 | no | 484.7 | 00000000 | 92a0308a |
| comb_tex_x_prim | ci8 | no result | — | — | — |

Crash recovery hit a display assertion; teardown loaded park ROM but got no AUX reboot reply. Console waits for owner power-cycle.

Run: 2026-11-17 20:31:54–20:31:57 UTC on SC64 SCv2 (`SC64A9NQ69`); ROM emitted `T64BENCH,END`.
Source: bench/Tick commit `e04969d1`; ROM build tag `4cd732fd`; ROM SHA-256 `5fc672db45acb1bd72a4c63df347a95a427608227446b990d50db79add9f8973`; ELF SHA-256 `ff961a82df271a7a334e29d93f810c993094cc9c81ff7ebcdaa013792fbf40a7`.
Capture: `/Volumes/NVM/Tensor64-Private/working/console_quant_microbench_20261117T203153Z` (`guest_usb.bin`, decoded `guest_usb.log`, `capture.json`, `tick_compare.json`).

`make test && make` passed with `N64_INST=$HOME/.local/share/n64-toolchain`. Per-slab is one 8×128 kernel; Tick is `SIM-PIPE-UNVALIDATED`, instruction-path only (no DMA, prologue, or contention). Δ is physical minus Tick; percent is Δ/Tick.

| Kernel | Physical RSP clocks/slab | Tick RSP clocks/slab | Δ | Δ % | `max_err` |
|---|---:|---:|---:|---:|---:|
| W16 Q15 | 183.166 | 152.98 | +30.186 | +19.73% | 0.0 |
| W8 LPV | 183.777 | 152.98 | +30.797 | +20.13% | 0.0 |
| W8 LUV | 183.749 | 152.98 | +30.769 | +20.11% | 0.0 |
| W4 serial | 629.658 | 628.98 | +0.678 | +0.11% | 15929.0 |
| W4 grouped | 357.256 | 356.98 | +0.276 | +0.08% | 13087.0 |
| W4 swpipe | 393.701 | 390.98 | +2.721 | +0.70% | 18723.0 |
| W4 dualfill | 420.457 | 420.98 | −0.523 | −0.12% | 13087.0 |

All four W4 rows printed `errors=1`; the four nonzero `max_err` values were sent to tensor64-lead. Kernel sources were not changed. W16/W8 rows printed `errors=0`.

| Format | Bytes/slab | Measured DMA ticks/slab | Measured DMA RSP clocks/slab |
|---|---:|---:|---:|
| W16 | 2048 | 333.609 | 444.812 |
| W8 LPV | 1024 | 212.437 | 283.249 |
| W8 LUV | 1024 | 214.296 | 285.728 |
| W4 serial | 512 | 143.968 | 191.957 |
| W4 grouped | 512 | 148.453 | 197.937 |
| W4 swpipe | 512 | 148.921 | 198.561 |
| W4 dualfill | 512 | 147.968 | 197.290 |

CPU W4→int16 dequant: 3547 ticks/slab, `max_err=0.0`. CPU/RSP handoff completed for every mode; rows give total ticks/slab and DMA-wait ticks/slab:

| Mode | RSP reps | CPU dequant | Total | DMA wait |
|---|---:|---:|---:|---:|
| poll_status | 1 | no | 1388 | 340 |
| poll_status | 1 | yes | 6143 | 369 |
| poll_status | 16 | no | 3461 | 348 |
| poll_status | 16 | yes | 6129 | 372 |
| poll_semaphore | 1 | no | 1276 | 348 |
| poll_semaphore | 1 | yes | 5881 | 369 |
| poll_semaphore | 16 | no | 3322 | 343 |
| poll_semaphore | 16 | yes | 5941 | 374 |
| irq | 1 | no | 1256 | 343 |
| irq | 1 | yes | 5925 | 374 |
| irq | 16 | no | 3275 | 321 |
| irq | 16 | yes | 5922 | 377 |
| serial | 1 | no | 1388 | 342 |
| serial | 1 | yes | 6287 | 384 |
| serial | 16 | no | 3479 | 350 |
| serial | 16 | yes | 8261 | 361 |

The ROM reached END and all four IRQ handoffs returned; no SP-IRQ hang. Runner captured the full USB log but its post-run variant parser raised on `re.Match.decode` after END. The captured log was independently parsed and compared with `predict_pipe.py`; parser fix `ee9ff599` passed against the capture. No second hardware run was made.
