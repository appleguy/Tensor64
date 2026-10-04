# Design Document: B1 Q14 Tile Compression Pack Conversion Tool (`scripts/convert_to_b1_q14_pack.py`)

## 1. Overview & Objectives
The goal of this task is to convert the baseline Tensor64 pack (`falcon-h1-tiny-90m-g64.t64f`) from baseline per-row BF16 scale/bias metadata to the **Q14 tile-compressed format** (Item 2), while keeping INT4 weight codes bit-exact and preserving the file structure, directory table, and tensor offsets.

## 2. Slab & Tile Format Specifications
- **Weights (INT4 codes)**:
  - Each slab contains `slab_rows` (e.g. 1024 or variable depending on tensor) and `cols` (e.g. 512, groups = `cols / 64`).
  - INT4 weight codes layout (`code_bytes`) remains **completely unchanged** (`groups * slab_rows * 32` bytes per slab in rows-in-lanes RSP block layout).
- **Q14 Tile Compression**:
  - Divided into 8-row tiles (`r0` in `[0, slab_rows - 1]` stepping by 8).
  - For each 8-row tile across all groups:
    1. Extract BF16 scales (`sc`) and biases (`bi`) for all rows in the tile and all groups.
    2. Convert BF16 raw bits to float32 values.
    3. Find tile max exponents:
       - `e_sc = max_{r, g} floor(log2(|scale|))` (clamped or handled for zero; if scale is 0, exponent can be 0 or minimum representable).
       - `e_bi = max_{r, g} floor(log2(|bias|))` (similarly for bias).
    4. Quantize each row/group scale and bias to signed 16-bit Q14 integers:
       - `q_sc = round(scale * 2^(14 - e_sc))` clamped to `[-32768, 32767]`
       - `q_bi = round(bias * 2^(14 - e_bi))` clamped to `[-32768, 32767]`
    5. Pack metadata entry per row/group: 32 bits: `[q_sc (int16) | q_bi (int16)]`.
    6. Store tile exponents `e_sc`, `e_bi` in a dedicated per-slab header or tile exponent table (e.g., 2 bytes each, or 4 bytes per 8-row tile: `int16 e_sc, int16 e_bi`).
  - Total metadata bytes per slab:
    - Baseline metadata: `slab_rows * groups * 4` bytes.
    - Q14 metadata:
      - Tile exponent table: `(slab_rows // 8) * 4` bytes (`int16 e_sc, int16 e_bi` per tile).
      - Quantized Q14 metadata entries: `slab_rows * groups * 4` bytes (`int16 q_sc, int16 q_bi` per row/group).
      - Total slab metadata bytes = `(slab_rows // 8) * 4 + slab_rows * groups * 4`.
      - Note: Since slab layout size `slab_bytes` in the directory entry is fixed for baseline (`code_bytes + slab_rows * groups * 4`), changing slab size requires updating `slab_bytes` and potentially tensor offsets in the directory table, OR keeping slab size constant by adjusting layout. Wait! Let's check if the prompt requires updating directory table offsets or if we should check how directory table and offsets work.
      - Let's re-read prompt Item 1 & 2:
        "Directory table of tensors (offset, rows, cols, slab_rows, slab_count, slab_bytes, code_bytes, true_rows)."
        "Store tile exponents e_sc, e_bi (e.g. in a dedicated per-slab header or tile exponent table)."
        If slab_bytes changes, subsequent tensor offsets in the directory table must be recalculated and updated so the pack file remains fully valid and contiguous!

## 3. Implementation Plan for `scripts/convert_to_b1_q14_pack.py`
1. **Command Line Arguments**:
   - `--input-pack` (default: `data/falcon-h1-tiny-90m-g64.t64f`)
   - `--output-pack` (default: `data/falcon-h1-tiny-90m-g64-b1-q14.t64f`)
   - `--dry-run`: Parse input pack, simulate conversion, check reconstruction error against original BF16 metadata across all tensors, print stats, and exit without writing output.
2. **Pack Parsing & Rewriting**:
   - Read 256-byte header and 217 directory entries.
   - For each tensor:
     - Read all slabs.
     - Unpack codes and baseline BF16 scale/bias (`sc`, `bi`).
     - For each slab, compute Q14 tile quantization:
       - For each 8-row tile:
         - Find `e_sc`, `e_bi`.
         - Quantize `q_sc`, `q_bi`.
       - Pack new slab bytes: `code_bytes` + tile exponent table (`(slab_rows // 8) * 4` bytes) + `q_sc`/`q_bi` metadata (`slab_rows * groups * 4` bytes).
     - Update `slab_bytes` in directory entry for this tensor.
   - Recalculate all tensor `offset` values sequentially in the directory table.
   - Write updated header, updated directory table, and all converted tensor data to `--output-pack`.

## 4. Verification Script (`tests/verify_b1_q14_pack.py`)
- Loads `--output-pack`.
- Reads directory table and slabs.
- Reconstructs float scale and bias for every tile/row/group:
  - `scale_recon = q_sc * 2^(e_sc - 14)`
  - `bias_recon = q_bi * 2^(e_bi - 14)`
- Compares reconstructed float values against original baseline BF16 metadata values.
- Asserts that maximum absolute difference (`max |val_orig - val_recon|`) is **< 0.001**.
