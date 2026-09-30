# Tensor64 research log

## 2026-09-30 — project initialization

### State

- Initialized the private `appleguy/Tensor64` repository.
- Preserved the original project brief at `docs/PROJECT_BRIEF.md`.
- The workspace is an M2 Ultra Mac Pro (arm64); Ares is installed natively.
- The official libdragon MIPS GCC toolchain has completed a native macOS/arm64 build (`mips64-elf-gcc 16.2.0`). SDK integration and ROM benchmarks are still pending. An x86-emulated container attempt failed inconsistently and was stopped; it will not be used for benchmark results.
- Model configs and HF revision metadata have been snapshotted for the public candidates. Several Meta/Google model repositories gate the raw config or weights even though their model cards and API metadata are public.
- No architecture or inference runtime has been selected.

### Initial hypotheses to test

1. Vocabulary and output projection may dominate the useful active-weight cost of a very small dense model.
2. Hybrid recurrent/convolutional blocks may lower persistent state and weight traffic, but RSP suitability must be measured rather than assumed.
3. Cartridge capacity alone does not establish an MoE advantage; expert fetch latency, routing, staging, and reuse determine whether sparse capacity is useful.
4. Matched miniature descendants are required before attributing language-quality differences to architecture.

### Next evidence

- Source-derived config and component accounting for the named current models.
- N64 CPU/RSP/emulator/storage capabilities and reproducible benchmark route.
- Prior-art audit of Legend of Elya and Colibri.
- A shared comparison protocol for any local checkpoint evaluations.

## 2026-09-30 — first architecture and hardware synthesis

See [the Phase 0 first report](PHASE0_FIRST_REPORT.md) for the evidence table and assumptions. Main update: SummerCart64 SD-sector commands can stage model pages at a selected cartridge address, so its 64 MiB SDRAM is a bank/window capacity rather than a hard limit on total checkpoint bytes. The per-token active weight traffic and real cartridge-to-RDRAM rate remain the limiting quantities to measure.

Current experimental shortlist is LFM2-style convolution + sparse attention and a deep/thin GQA Transformer, trained as matched small descendants with a deliberately smaller tokenizer. The released Granite Mamba2 and Qwen3.5 DeltaNet checkpoints demonstrate that hybrid state is not automatically small: their published-size recurrent state is too large for N64 RDRAM. A miniature sparse model remains a required control, not a presumed winner.

The prior-art audit found useful emulator results in Legend of Elya and weight-ownership/prefetch contracts in Colibri. Those findings influence the benchmark plan but do not select Tensor64's model architecture. All Elya timing values are Ares emulator results, not physical N64 measurements.

## 2026-09-30 — emulator timing fidelity

The live CEN64 `master`/`HEAD` still resolves to `e0641c8452a3ae8edcd2bf4e46794bb4eaafc076` (checked 2026-09-30). CEN64 calls itself cycle-accurate and models VR4300 cycles, making it a candidate for scoped CPU/core timing experiments. Its PI timing is explicitly heuristic (`bytes_to_copy / 2 + 100`, “Assume ~2 bytes/clock?”), and PI DMA data is copied wholesale on completion rather than incrementally. The inspected RI/RDRAM paths are direct reads/writes; that inspection does not establish a realistic arbitration/contended-bandwidth model. See [CEN64 PI](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/pi/controller.c), [RI](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/ri/controller.c), and [VR4300](https://github.com/n64dev/cen64/blob/e0641c8452a3ae8edcd2bf4e46794bb4eaafc076/vr4300/pipeline.c) source.

Use Ares as the practical libdragon functional emulator and for reproducible guest-side CP0/VI comparisons. Ares is recommended by libdragon for homebrew hardware compatibility and focuses on accuracy/preservation, but is not documented as cycle-accurate. Thus Ares timing is emulator evidence. CEN64 can be investigated for selected CPU/core timing cross-checks; neither emulator supports a validated end-to-end performance prediction of Tensor64 plus the SC64 SD→cart→PI→RDRAM path. Representative costs, especially DMA, contention, and streaming, need physical N64+SC64 calibration before performance rankings are treated as predictive.

The conclusion was reviewed by GPT-6.1 Sol against this source summary. It agreed with the boundary and advised phrasing the RI/RDRAM finding as “does not establish realistic arbitration” rather than asserting arbitration is wholly absent.
