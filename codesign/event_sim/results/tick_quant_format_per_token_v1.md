# Tick per-token pricing, four weight formats, context 64

ms/token. Weight resources run concurrently (overlap = max, serial = sum) then add attention (SIM-TICK) and Falcon Mamba (SIM carry-over from physical INT16/RSP scan + CPU prep/gate; not W8 FP32 state timing).
RSP=EXTRAPOLATED ledger from MEASURED-PHYS 0.518 cyc/MAC; PI=FLOOR at 2.4078 ticks/B; SP DMA=MEASURED-PHYS 365.53 MB/s x1.0785 PI (x2.228 when the CPU streams); CPU=EXTRAPOLATED from 12.2 MB/s (7 MB/s low).

## PleIAs/Monad (fastest: w4_g32_rsp)

| format | RSP | PI | SP DMA | CPU (low) | Mamba | attn | overlap | serial | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| w8_row_lpv | 334.3 | 2927.9 | 168.2 | 0.0 (0.0) | 0.0 | 1407.3 | 4335.2 | 4837.8 | pi_ms |
| w16_q15 | 334.3 | 5817.1 | 334.1 | 0.0 (0.0) | 0.0 | 1407.3 | 7224.4 | 7892.9 | pi_ms |
| w4_g32_rsp | 518.8 | 1636.0 | 94.0 | 0.0 (0.0) | 0.0 | 1407.3 | 3043.4 | 3656.2 | pi_ms |
| w4_cpu_dequant | 334.3 | 1636.0 | 744.6 | 11893.2 (20728.1) | 0.0 | 1407.3 | 13300.5 | 16015.5 | cpu_ms |

## tiiuae/Falcon-H1-Tiny-90M-Instruct (fastest: w4_g32_rsp)

| format | RSP | PI | SP DMA | CPU (low) | Mamba | attn | overlap | serial | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| w8_row_lpv | 529.6 | 4691.2 | 269.5 | 0.0 (0.0) | 332.2 | 431.8 | 5455.2 | 6254.3 | pi_ms |
| w16_q15 | 529.6 | 9348.3 | 537.0 | 0.0 (0.0) | 332.2 | 431.8 | 10112.3 | 11179.0 | pi_ms |
| w4_g32_rsp | 833.8 | 2629.2 | 151.0 | 0.0 (0.0) | 332.2 | 431.8 | 3393.2 | 4378.0 | pi_ms |
| w4_cpu_dequant | 529.6 | 2629.2 | 1196.5 | 19113.0 (33311.3) | 332.2 | 431.8 | 19877.0 | 24232.4 | cpu_ms |

Uncertainty: RSP terms +/-30% (ledger not traced; frozen plan puts W8 at 0.962 cyc/MAC, which would still be PI-bound); CPU term +/-70%; PI/SP DMA rates measured, bytes exact from shapes.
