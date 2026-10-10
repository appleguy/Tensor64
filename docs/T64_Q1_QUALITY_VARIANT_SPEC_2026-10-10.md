# Tensor64: Q1 Quality Variant Architecture Specification

**Date**: 2026-10-10  
**Status**: Approved for quality-first variant (~1 tok/s target, tick clock 46.875 MHz CP0 count).

---

## 1. Specification & Parameter Budget

- **Target Throughput**: ~1 token/s (~46.875M CP0 ticks per token).
- **PI Bandwidth Ceiling**: 11.982 MB/s measured => ~12 MB/token => ~24M INT4 params streamable/token, overlapped with RSP/SP-DMA (`pi_dma|sp_dma` concurrent, multipliers PI 1.0001 / SP 1.0427).
- **RSP Compute Ceiling**: 0.31 ticks/MAC measured on 16-bit kernel => ~151M MACs/s ceiling.
- **Model Topology (Decoder-only)**:
  - Hidden dimension ($d_{\text{model}}$): `512`
  - Layers: `10`
  - Attention: 8 Q heads / 2 KV heads (GQA), head_dim `64`, RoPE, RMSNorm
  - FFN: SwiGLU with inner dimension `1408`
  - Vocabulary: `8192` (new BPE), tied embedding/head
  - Context window: `512`

### Parameter Breakdown
- **Per Layer**:
  - Attention ($512 \times 512 + 2 \times 512 \times 128 + 512 \times 512$): `655,360` params
  - FFN ($3 \times 512 \times 1408$): `2,162,688` params
  - Total per layer: `2,818,048` params $\times 10$ layers = `28,180,480`
- **Embedding & Head**:
  - Tied embedding ($8192 \times 512$): `4,194,304` params
- **Total Parameters**: **~32.37M parameters**.
- **Storage Footprint (`b1_q14`)**:
  - Layer weights: `14.09 MB` + tile scales (one 16-bit scale per $8\times64$ tile $\approx +3\%$ overhead).
  - Head/Embedding: `2.10 MB`.

---

## 2. RDRAM Plan (8 MiB Budget)

- **System & OS / Libdragon / Heap**: ~2.3 MiB
- **KV Cache (INT8)**: 10 layers $\times$ 512 ctx $\times 2(K,V) \times 128$ dims = 1.31 MB
- **Activations / Stream Double Buffers**: ~0.6 MiB
- **Resident Head / Embedding**: 2.1 MB
- **Resident Layer Weights**: ~1.5 MB
- **Streamed per Token**: ~12.6 MB $\rightarrow$ ~1.05 s PI-bound ($\sim 0.95$ tok/s); compute ~32M MACs ($\sim 0.21$ s if INT4 kernel matches 16-bit rate).

---

## 3. Training & Validation Strategy

- **Training**: PyTorch training on WRX80 RTX 4090 (~11 h). Data mix: FineWeb-Edu 55% / TinyStories 35% / simple instruction 10%. QAT INT4 tile fake-quant last 25%, collapse gates (unique-token diversity, fixed-prompt generations) at every eval.
- **Mitigations**: INT3/INT2 quantization for select FFN tiles or fallback to 9 layers if bandwidth/compute budget tightens.
- **Validation Ladder**: U08b cpu|pi_dma contention $\rightarrow$ U23 physical probe of streamed INT4 layer pipeline (PI $\rightarrow$ RDRAM $\rightarrow$ SP-DMA $\rightarrow$ RSP INT4 GEMV) $\rightarrow$ full-model ROM.
