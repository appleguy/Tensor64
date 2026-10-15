# Actual pinned IBM, LiquidAI and Mamba checkpoint structure

Based on exact safetensors binary headers (not synthetic weights), pinned public model configs and the physical SC64 PWD5 rate.
INT4 g64 packing here is HYPOTHETICAL. Reported transfer times are PI-only floors, NOT a full-model latency simulator or tokens/s.
This header extractor does not download weights. Original IBM/Liquid checkpoint files were separately verified and saved in the private asset workspace.
No numerical-equivalence or physical N64 decode is asserted.

| Model | Layer types | Actual tensors | INT4 matrix stream/token | PI floor | BF16 state incl. 256 hot KV |
|---|---|---:|---:|---:|---:|
| ibm-granite/granite-4.0-h-350m | mamba=28, attention=4 | 370 | 182.38 MiB | 12.95 s | 11.79 MiB |
| LiquidAI/LFM2.5-230M | conv=8, full_attention=6 | 132 | 123.19 MiB | 8.75 s | 3.05 MiB |
| state-spaces/mamba-130m-hf | mamba=24 | 242 | 69.12 MiB | 4.91 s | 1.34 MiB |

Important: IBM Granite 4.0-H-350M has 0 MoE experts despite GraniteMoeHybrid class name.
Its Mamba2 recurrent BF16 state alone exceeds N64 RDRAM; compression/tiling must be explicitly numerically verified.
LFM2.5 has short convolution plus GQA; pure Mamba 130M is an additional all-state-space control.
Head weights are transferred once/token; plain tensor weight bytes do NOT capture quantization quality, CPU/RSP overhead,
Mamba state updates, DSP kernels, parallel transfers, buffering, or actual N64 total latency.
