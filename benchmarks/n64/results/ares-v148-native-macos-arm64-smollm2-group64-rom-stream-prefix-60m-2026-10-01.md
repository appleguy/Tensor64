# SmolLM2 groupwise INT4 ROM stream probe

**Date:** 2026-10-01  
**Result:** 60 MiB ROM-filesystem stream completed in 12.130 guest-counter seconds (5.186 MB/s).

This probe streamed a 60 MiB prefix of the pinned MLX-LM group-size-64 INT4 checkpoint from the N64 ROM filesystem under Ares. It measured ROM-backed filesystem reads and RDRAM use. It did not load tensor metadata into the Tensor64 decoder, calculate logits, or generate tokens.

## Inputs and environment

- Checkpoint: `HuggingFaceTB/SmolLM2-135M-Instruct`, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
- Groupwise INT4 source file: 75,790,438 bytes; SHA-256 `01de5770f19a17f31283094994368e6a4d7c9e898dc703b2ba6e719afd2a34e4`.
- Streamed file: first 62,914,560 bytes (60 MiB); SHA-256 `de3f78990cc325627d00e6e09d83dcc84e65904bfeea549171f54f22c512dbc1`.
- ROM artifact: `benchmarks/n64/tensor64_smol_stream_60m_probe_v3.z64`; 64,143,360 bytes; SHA-256 `bd53fe3b54e473599fb29e7c68b5a15ee3a1b3e34ba02336d63fa2914fb93089`.
- Emulator: Ares v148, macOS arm64; Homebrew Mode enabled for ISViewer logging.
- Guest configuration: 46.875 MHz counter, 8 MiB RDRAM, Expansion Pak enabled.
- Probe: 64 KiB high-offset read followed by a complete sequential read in 64 KiB chunks; source cursor starts at byte zero.

## Measurements

| Metric | Result |
| --- | ---: |
| High-offset 64 KiB read | 592,543 guest ticks (about 12.64 ms) |
| Full 60 MiB sequential read | 568,629,343 guest ticks |
| Reported guest time | 12.130 s |
| Reported throughput | 5.186 MB/s |
| End-of-file signature / rolling stream signature | `058345ed` / `a67f52ba` |
| RDRAM detected | 8,388,608 bytes |
| Probe completion | passed; all 62,914,560 bytes read |

The benchmark records and console metrics are in the adjacent `.log` file. Ares documents Homebrew Mode as enabling ISViewer output in its [v134 release notes](https://ares-emu.net/news/ares-v134-released).

## Interpretation

At the observed 5.186 MB/s, one sequential pass over the full 75,790,438-byte groupwise checkpoint would take approximately **14.6 guest seconds**. This is a linear estimate from the measured 60 MiB prefix. It exceeds the project's approximate 10-second-per-token target before model computation if a full checkpoint pass were required for each generated token. Reuse, quantization/packing changes, or a substantially different storage path could change the result.

The measurement uses Ares's guest counters and its ROM filesystem. It is an emulator estimate; it does not measure SummerCart64/EverDrive SD transfer or physical N64 performance. The full checkpoint exceeds the size at which Ares v148 keeps ISViewer output enabled, so the captured run uses a prefix small enough for logger output. At the time of this capture, no Smol projection had run in Ares; a later single-projection result is documented in the [layer-0 Q-projection report](ares-v148-native-macos-arm64-smollm2-layer0-qproj-g64-real-activation-8m-2026-10-01.md).

## Review and next experiment

GPT-6.1 Sol at Low reasoning assessed the result as a warning against naively rereading the complete weight file per token, rather than a basis to reject SmolLM2. The estimate assumes uniform throughput over the unmeasured tail and that every tensor byte is read on every token. The next highest-value test is one representative layer using its real tensor byte ranges: stream into bounded buffers, unpack groupwise INT4, run a fixed-input matrix-vector operation, and record read, unpack, compute, and total guest ticks separately. Compare its output with the pinned MLX reference. This will expose the real per-layer costs before building the full decoder. Higher reasoning and Astra are not warranted for this measurement gate.
