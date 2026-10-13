# Tensor64: first SHA-verified trained G3 INT4 full-group pack and gated N64 path

Date: 2026-10-13. This is **hardware co-design only**. No new model training, no authored Ultra persona data used for any new training, no software or model release, and no real console upload/boot. Native WRX80 CUDA model training remains blocked by the >=16,384 MiB GPU-free threshold; 3,499 MiB were free with inference preserved. The old historical G3 source included 2% authored persona; its trained weights may be used **only for private N64 execution validation**, never as the new clean factual training control or a public artifact.

## Actual trained-source proof

Windows native CPU, no GPU allocation: original 80k-step G3 checkpoint in `T:\z-scratch\t64q1\runs\overnight_streamed_long_20261012_v1\study80k_G3_2groups2layers3passes_f2304\final.pt`. Checkpoint SHA256:
`13c532c851f14e82d7b1e96236f87b6ec91cf034c33186d926e1060a8657723c`.

Source completion receipt independently pinned the same checkpoint and tokenizer SHA. Source architecture: 2 distinct groups x2 physical transformer layers x3 recurrent passes, FFN2304, GQA n_heads8/KV_heads2, d_model512, tied 8192-word embedding/output head, shared recurrent KV, 80k steps/655,360,000 observed training-token positions, completed QAT. This is **not** the latest persona-free G11 or the latest refined 1.22B corpus.

New private create-only Windows bundle: `T:\z-scratch\t64q1\runs\real_G3_int4_fp16tile_pack_20261013_v2`. The **v1 bundle is explicitly superseded** because its manifest mistakenly advertised legacy Q14 metadata; its payload was already FP16tile. The v2 schema is `t64-private-trained-G3-2x2x3-INT4-FP16tile-group-pack-v2`.

| Private artifact | Bytes | SHA256 |
|---|---:|---|
| `codesign_experts.bin`, 2× genuine trained G3 groups | **8,454,144** | `002a0955a9fc53ee900576b779e840c88cd2611aadd81473854224a41ee20b63` |
| `tied_embedding_head_int4_fp16tile.bin` | 2,113,536 | `cd15aa7d7f187bdc100547c8d2787ea8b80ee8f647cb909052f9b632b9f13c9f` |
| `norms_and_step_embeddings_fp32_be.bin` | 43,008 | `066cdd9fbfae2f7501344e747beb1f872384dfba56e54ba649ab72a447f5d454` |
| `manifest.json` | 9,101 | `248f6367c82f846126a482e18dbe7bf699e274ae4f6a045de00a8f1f4c4d017f` |

**Critical packing discovery:** the existing physical PI group geometry of exactly **4,227,072 bytes** assumes **2 metadata bytes per 8×64 INT4 tile**, not the **4 bytes per tile** of the legacy `T64Q1PAK` Q14/exponent format. Using Q1 would add **16,384 bytes per group** and break the established PI size. This is a *new format* with unchanged deployed RSP-laned signed INT4 nibble packing and **one BE IEEE-754 FP16 scale per tile**; it is not binary compatible with Q1's old scale decoder. Python exporter, independent Python readback and separately compiled native C decoder all distinguish the formats.

Independent Windows CPU readback: verified **all 28 trained physical-layer weight matrix records** (4×7), correct offsets without holes, group sizes, all file SHA256s, aligned head, full norm/step tensor byte identity, **1,508 independently sampled INT4 quantized cells** matched historical tensor quantization, and max observed absolute FP16 scale rounding difference **0.000066363**. Original checkpoint was not modified. Private numeric readback receipt:
`T:\z-scratch\t64q1\runs\real_G3_int4_fp16tile_independent_readback_20261013_v2.json`.

## Source, gated build integration, tests

- `experiments/t64_quality/export_real_G3_group_int4_v1.py`: SHA-pinned original checkpoint, create-only private bundle export, tile quantization/size/oracle.
- `experiments/t64_quality/verify_real_G3_group_int4_v2.py`: **independent** trained-tensor offset, INT4 byte, FP16 scale and FP32 norm/head readback.
- `benchmarks/n64/g3_int4_tile_decode.{h,c}`: endian-stable C decoder for FP16 tile scale + RSP lanes; group-level proof validates all scales and sampled cells, with no inference claim.
- `benchmarks/n64/grouped_stream_probe.c` guarded under **`T64_GROUPED_TRAINED_I4=1`**: after PI reads, verifies one actual trained group's 2×7 matrix records and logs `G3_TRAINED_GROUP` outside timing; existing synthetic probe remains the default.
- `benchmarks/n64/Makefile` mode **`MODEL_GROUPED_TRAINED_I4=1`**, fail-closed unless `MODEL_GROUPED_STREAM_PROBE=1`, `MODEL_GROUPED_MEM256=1`, `MODEL_GROUPED_I4_PI=1`, and private learned `MODEL_GROUPED_TRAINED_ASSET_PATH`, `MODEL_GROUPED_TRAINED_MANIFEST_PATH`, and exact `MODEL_GROUPED_TRAINED_ASSET_SHA256` are supplied. No default asset substitution or implicit training/ROM upload.
- `scripts/copy_real_g3_trained_asset.py`: private source path, strict v2 SHA/schema/release guards, create-only copy and readback into fresh DFS root. No physical console actions.
- Regression tests: `scripts/test_trained_g3_makefile_gate.py`, `scripts/test_copy_real_g3_trained_asset.py`, `benchmarks/n64/test_g3_int4_tile_decode.py`, `experiments/t64_quality/test_export_real_G3_group_int4_v1.py`, `experiments/t64_quality/test_verify_real_G3_group_int4_v2.py`. **20 host tests passed** in last focused test run. The new N64 source, including opt-in trained group code, compiled under the actual MIPS target compiler; no ROM produced by that compile-only test.

## N64 complete-decoder remaining gates

This export/CRC/layout step **does not** make a full autoregressive decoder. Physical N64 prior tests (independently verified raw ROM/SRAM) measured ~11.9808 MB/s 5/7/15/1 PI, and production RSP INT4 fixture concurrent/serial ~0.8939 only with explicit `rspq_flush()`, but executed *synthetic* weight groups. Partial heap-instrumented fixture has only 326,088 bytes remaining and is **not** a complete live activation/attention/KV/stack high-water measurement.

Remaining before real trained Ultra tok/s:
1. Move private G3 bundle to the Mac Pro's private staging via an owner-authorized method, preserve SHA on transfer, and use an **isolated** N64 build directory with opt-in trained-asset mode. N64 RSP code must decode per-tile FP16 scale or convert to an explicitly costed internal representation.
2. Add and validate actual grouped forward with attention/RoPE, 256-token hot KV, step embeddings, tied vocabulary head, norm/FFN and proper recurrent semantics. Existing `t64_q1_decoder.c` is 10-layer/80-context and not equivalent.
3. Add 128/256KiB tiled prefetch, explicit `rspq_flush()`, measured RSP/PI/CPU concurrency, true memory max with stack/activation/KV/metadata, and physical generated tokens from checkpoint SHA-bound ROM.
4. Only when the separate N64 lane has exclusive `sc64_lock`, execute a strict guest ROM-ID/SRAM DONE/CRC capture without interrupting production jobs or others' console experiments. Distinguish real tok/s from analytical speed.

The new dense English/facts training recipe and matched MoE32 E128/E256, QAT25/50% recipes remain SHA-pinned and GPU-blocked. No files belonging to independent data/console agents were overwritten.

## Final native-Windows staging proof (after gated build integration)

Commit `e4ef2af` installed the guarded source/C/Makefile pipeline. Native WRX80 Windows ran **17 passing pack/source/MoE tests** after fast-forward to that commit. Then `scripts/copy_real_g3_trained_asset.py` created only a new private, isolated DFS source at `T:\z-scratch\t64q1\runs\real_G3_offline_DFS_staging_20261013_v1\codesign_experts.bin` from v2's independently verified bundle. SHA256 readback **`002a0955a9fc53ee900576b779e840c88cd2611aadd81473854224a41ee20b63`**; 8,454,144 bytes. The script confirms no ROM, no N64 access, no model release. This staging remains on WRX80; Mac Pro private source sync, N64 ROM build and physical launch are **not performed**. GPU remained at **20,644 MiB used, 3,499 MiB free**, so CUDA training did not start and Windows inference stayed intact.
