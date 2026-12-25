"""FP32 symmetric products for the supported fast Muon expert buckets."""

import torch
import triton
import triton.language as tl


@triton.jit
def _syrk(X, Y, ROWS: tl.constexpr, INNER: tl.constexpr,
          SB: tl.constexpr, SR: tl.constexpr, SK: tl.constexpr,
          ALPHA: tl.constexpr, BETA: tl.constexpr,
          BLOCK: tl.constexpr, BLOCK_K: tl.constexpr):
    tile = tl.program_id(0)
    batch = tl.program_id(1)
    # Invert the triangular number to assign one CTA per lower-triangular tile.
    tile_row = ((tl.sqrt_rn(8.0 * tile + 1.0) - 1.0) * 0.5).to(tl.int32)
    tile_col = tile - tile_row * (tile_row + 1) // 2
    local = tl.arange(0, BLOCK)
    row = tile_row * BLOCK + local
    col = tile_col * BLOCK + local
    k = tl.arange(0, BLOCK_K)
    left = X + batch * SB + row[:, None] * SR + k[None, :] * SK
    right = X + batch * SB + col[None, :] * SR + k[:, None] * SK
    acc = tl.full((BLOCK, BLOCK), 0.0, tl.float32)
    for _ in range(INNER // BLOCK_K):
        acc = tl.dot(tl.load(left), tl.load(right), acc, input_precision="ieee")
        left += BLOCK_K * SK
        right += BLOCK_K * SK

    if BETA != 0.0:
        original = tl.load(X + batch * SB + row[:, None] * SR + col[None, :] * SK)
        acc = tl.fma(ALPHA, acc, BETA * original)
    elif ALPHA != 1.0:
        acc *= ALPHA

    output = Y + batch * ROWS * ROWS
    direct = output + row[:, None] * ROWS + col[None, :]
    mirror = output + col[:, None] * ROWS + row[None, :]
    if tile_row == tile_col:
        tl.store(direct, acc, local[:, None] >= local[None, :])
        tl.store(mirror, tl.trans(acc), local[:, None] < local[None, :])
    else:
        tl.store(direct, acc)
        tl.store(mirror, tl.trans(acc))


def symmetric_product(x, *, alpha=1.0, beta=0.0):
    """Compute X Xᵀ or alpha X Xᵀ + beta X for a symmetric square X."""
    batch, rows, inner = x.shape
    block, block_k = 32, 16
    tiles = rows // block
    out = torch.empty((batch, rows, rows), dtype=x.dtype, device=x.device)
    _syrk[(tiles * (tiles + 1) // 2, batch)](
        x, out, rows, inner, *x.stride(), alpha, beta, block, block_k, num_warps=4,
    )
    return out
