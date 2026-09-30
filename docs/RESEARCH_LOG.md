# Tensor64 research log

## 2026-09-30 — project initialization

### State

- Initialized the private `appleguy/Tensor64` repository.
- Preserved the original project brief at `docs/PROJECT_BRIEF.md`.
- No architecture or inference runtime has been selected.
- The workspace is an M2 Ultra Mac Pro, but no N64 emulator or N64 cross-compiler was found on `PATH` during initial inspection.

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
