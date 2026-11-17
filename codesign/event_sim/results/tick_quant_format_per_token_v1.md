# Tick per-token pricing, four weight formats, context 64

ms/token. Weight resources run concurrently (overlap = max, serial = sum) then add attention (SIM-TICK) and Falcon Mamba (MEASURED-PHYS, full precision).
RSP=EXTRAPOLATED ledger from MEASURED-PHYS 0.518 cyc/MAC; PI=FLOOR at 2.4078 ticks/B; SP DMA=MEASURED-PHYS 65.6 MB/s x1.0427; CPU=EXTRAPOLATED from 12.2 MB/s (7 MB/s low).

## PleIAs/Monad (fastest: w4_g32_rsp)

| format | RSP | PI | SP DMA | CPU (low) | Mamba | attn | overlap | serial | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| w8_row_lpv | 334.3 | 2927.9 | 906.0 | 0.0 (0.0) | 0.0 | 1850.3 | 4778.1 | 6018.5 | pi_ms |
| w16_q15 | 334.3 | 5817.1 | 1800.0 | 0.0 (0.0) | 0.0 | 1850.3 | 7667.3 | 9801.7 | pi_ms |
| w4_g32_rsp | 518.8 | 1636.0 | 506.3 | 0.0 (0.0) | 0.0 | 1850.3 | 3486.3 | 4511.4 | pi_ms |
| w4_cpu_dequant | 334.3 | 1636.0 | 1800.0 | 11893.2 (20728.1) | 0.0 | 1850.3 | 13743.4 | 17513.9 | cpu_ms |

## tiiuae/Falcon-H1-Tiny-90M-Instruct (fastest: w4_g32_rsp)

| format | RSP | PI | SP DMA | CPU (low) | Mamba | attn | overlap | serial | bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| w8_row_lpv | 529.6 | 4691.2 | 1451.6 | 0.0 (0.0) | 332.2 | 764.0 | 5787.3 | 7768.6 | pi_ms |
| w16_q15 | 529.6 | 9348.3 | 2892.8 | 0.0 (0.0) | 332.2 | 764.0 | 10444.5 | 13866.9 | pi_ms |
| w4_g32_rsp | 833.8 | 2629.2 | 813.6 | 0.0 (0.0) | 332.2 | 764.0 | 3725.4 | 5372.8 | pi_ms |
| w4_cpu_dequant | 529.6 | 2629.2 | 2892.8 | 19113.0 (33311.3) | 332.2 | 764.0 | 20209.2 | 26260.8 | cpu_ms |

Uncertainty: RSP terms +/-30% (ledger not traced; frozen plan puts W8 at 0.962 cyc/MAC, which would still be PI-bound); CPU term +/-70%; PI/SP DMA rates measured, bytes exact from shapes.
