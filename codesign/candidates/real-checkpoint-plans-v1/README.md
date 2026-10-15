# Real published checkpoint: directory-grounded Tensor64 execution plans

No synthetic model was used. Both plans parse the actual packed checkpoint directory;
SmolLM2 packed matrix shapes are additionally checked against the original BF16 safetensors.
Numbers are PHYSICAL PI-measurement-based ANALYTIC transfer **floors**, not end-to-end latency estimates.
Uncalibrated CPU, Mamba, attention and launch scheduling costs are intentionally left unmapped.

| Model | Packed MiB | Matrices | Full weights/token MiB | Pinned head scenario MiB | PI full/pinned seconds | Decoder compatible |
|---|---:|---:|---:|---:|---:|---|
| tiiuae/Falcon-H1-Tiny-90M-Instruct | 49.69 | 217 | 48.87 | 46.90 | 3.471/3.331 | yes |
| HuggingFaceTB/SmolLM2-135M-Instruct | 72.79 | 211 | 72.14 | 72.14 | 5.124/5.124 | NO, format mismatch |

## Unmapped stages / next validation

1. Implement CPU/Mamba/attention stage probes matched to actual Falcon shapes; leave those stages UNKNOWN until measured.
2. Generate T64SMF03 pack from the pinned real SmolLM2 quant checkpoint; current T64SMF01 file is incompatible.
3. Acquire a full physical-console run with exclusive SC64 lock; freeze predicted intervals before capturing hardware.
4. Score PI, RSP and CPU stages separately. Keep held-out comparisons independent of calibration and emulator.
