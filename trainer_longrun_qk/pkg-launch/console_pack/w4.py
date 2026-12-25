"""GPTQ rounding and activation-weighted scales for the console W4 tile."""

import numpy as np

from trainer_core.l1 import quant

F32 = np.float32
SUPPORTED = (0, 1)


def _peak_scale_flat(tiles):
    positive = np.maximum(tiles, F32(0.0)).max(axis=(-2, -1))
    negative = np.maximum(-tiles, F32(0.0)).max(axis=(-2, -1))
    return np.maximum(
        np.maximum(positive / F32(7.0), negative / F32(8.0)), F32(1e-8)
    ).astype(np.float32)


def _baseline_q15_flat(tiles, exponent):
    scales = _peak_scale_flat(tiles)
    q15 = np.rint(scales * F32(32768.0) / F32(2**exponent))
    return np.clip(q15, 1.0, 32767.0).astype(np.int32)


def _effective32(q15, exponent):
    # Exact operation order of quant._quantize_tiles.
    q15f = np.asarray(q15).astype(np.float32)
    return q15f * F32(2**exponent) / F32(32768.0)


def _codes_and_cost(tiles, q15, exponent, h_tile=None, need_codes=False):
    eff = _effective32(q15, exponent)  # (T,)
    codes = np.rint(tiles / eff[:, None, None])
    np.clip(codes, -8.0, 7.0, out=codes)
    deq = codes * eff[:, None, None]
    diff = deq.astype(np.float64) - tiles.astype(np.float64)
    diff *= diff
    if h_tile is not None:
        diff *= np.asarray(h_tile, dtype=np.float64)
    cost = diff.sum(axis=(-2, -1))
    if need_codes:
        return cost, codes
    return cost, None


def _search_q15_flat(tiles, exponent, h_tile=None):
    """Search per-tile integer Q15 scales for minimum squared error.

    The incumbent peak scale is always evaluated. Candidates come from a
    geometric grid bracketing the peak scale (including clipping outliers),
    then three progressively finer relative scans around the current
    per-tile winner, then integer neighbours +-1..6. Every comparison is on
    the exact stored float32 grid. Optional h_tile broadcasts against
    (T,8,64), e.g. (T,1,64), for activation-weighted tiles. Tiles are
    independent, so the result is deterministic.
    """
    unit = float(2**exponent) / 32768.0
    peak_q = _baseline_q15_flat(tiles, exponent)
    best_k = peak_q.copy()
    best_cost, _ = _codes_and_cost(tiles, best_k, exponent, h_tile)

    def test(candidate):
        nonlocal best_k, best_cost
        cand = np.clip(candidate, 1, 32767).astype(np.int32)
        cost, _ = _codes_and_cost(tiles, cand, exponent, h_tile)
        win = cost < best_cost
        np.copyto(best_k, cand, where=win)
        np.copyto(best_cost, cost, where=win)

    peak_s = peak_q.astype(np.float64) * unit
    for factor in np.geomspace(1.0, 0.001, 21)[1:]:
        test(np.rint(peak_s * factor / unit).astype(np.int64))
    for lo, hi, n in ((0.72, 1.28, 13), (0.92, 1.08, 13), (0.985, 1.015, 9)):
        base = best_k.copy()
        for ratio in np.linspace(lo, hi, n):
            test(np.rint(base * ratio).astype(np.int64))
    for delta in range(1, 7):
        base = best_k.copy()
        test(base + delta)
        test(base - delta)
    return best_k.astype(np.uint16)


def quantize_w4_gptq(
    weight,
    H,
    h=None,
    scale_policy="act",
    exponent=None,
    allowed=SUPPORTED,
    damp=0.01,
    blend=0,
):
    """Tile-respecting GPTQ-style error-compensated rounding.

    Each 8x64 tile has one Q15 scale selected at the start of its 64-column
    group from the current adjusted weights (peak, unweighted MSE, or
    activation-second-moment weighted). Columns are quantized left to right;
    each rounding error is propagated to later columns with H^{-1}, where H is
    the calibrated E[x x^T] (damped 1% of mean diagonal). The single matrix
    exponent and all Q15/code ranges remain those of the stored W4 format.
    """
    matrix = np.ascontiguousarray(weight, dtype=np.float32)
    if matrix.ndim != 2:
        raise quant.QuantError("matrix must be two-dimensional")
    rows, cols = matrix.shape
    if rows % 8:
        raise quant.QuantError(f"rows {rows} not a multiple of 8")
    groups = (cols + 63) // 64
    tiles0, _ = quant._tile_pad(matrix)
    peak_scales = _peak_scale_flat(tiles0.reshape(-1, 8, 64)).reshape(
        tiles0.shape[0], groups
    )
    if exponent is None:
        chosen = quant._choose_exponent(peak_scales, allowed)
    else:
        chosen = int(exponent)
        if allowed is not None and chosen not in allowed:
            raise quant.UnsupportedExponent(
                f"exponent {chosen} outside guest set {tuple(allowed)}"
            )
        q15 = np.rint(peak_scales * F32(32768.0) / F32(2**chosen))
        if float(q15.max()) > 32767.0:
            raise quant.UnsupportedExponent("explicit exponent overflows Q15 scales")
    W = np.zeros((rows, cols), dtype=np.float64)
    W[:, :] = matrix.astype(np.float64)
    Hm = np.asarray(H, dtype=np.float64)
    if Hm.shape != (cols, cols):
        raise ValueError(f"H shape {Hm.shape} != ({cols},{cols})")
    Hm = 0.5 * (Hm + Hm.T)
    # A blend of one lets infrequently activated lanes contribute mean(h) to scale selection.
    if blend and h is not None:
        h = np.asarray(h) + blend * float(np.mean(h))
    mean_diag = float(np.mean(np.diag(Hm))) if cols else 1.0
    lam = max(damp * (mean_diag if mean_diag > 0 else 1.0), 1e-12)
    Hd = Hm.copy()
    Hd[np.diag_indices(cols)] += lam
    Hinv = np.linalg.inv(Hd)
    Hinv = 0.5 * (Hinv + Hinv.T)
    # GPTQ Algorithm 1: propagate errors along the upper Cholesky factor of H^-1, so each
    # column's update uses the inverse Hessian of the columns still to be quantized.
    U = np.linalg.cholesky(Hinv).T

    codes_full = np.zeros((rows, cols), dtype=np.int8)
    scales = np.zeros((groups, rows // 8), dtype=np.uint16)
    h_pad = None
    if scale_policy == "act":
        if h is None:
            raise ValueError("act scale_policy requires h")
        h_pad = np.zeros(groups * 64, dtype=np.float32)
        arr = np.asarray(h, dtype=np.float32)
        if arr.shape != (cols,):
            raise ValueError(f"h shape {arr.shape} != ({cols},)")
        h_pad[:cols] = np.maximum(arr, 0.0)
    for g in range(groups):
        gc = slice(g * 64, (g + 1) * 64)
        gcols = min((g + 1) * 64, cols) - g * 64
        tile_w = np.zeros((rows // 8, 8, 64), dtype=np.float32)
        tile_w[:, :, :gcols] = W[:, gc].reshape(rows // 8, 8, gcols)
        if scale_policy == "peak":
            q15 = _baseline_q15_flat(tile_w, chosen)
        elif scale_policy == "mse":
            q15 = _search_q15_flat(tile_w, chosen, h_tile=None)
        elif scale_policy == "act":
            h_tile = h_pad[gc].reshape(1, 1, 64)
            q15 = _search_q15_flat(tile_w, chosen, h_tile=h_tile)
        else:
            raise ValueError(scale_policy)
        q15 = np.clip(q15, 1, 32767).astype(np.uint16)
        scales[g, :] = q15
        eff_rb = _effective32(q15, chosen).astype(np.float64)
        eff_rows = np.repeat(eff_rb, 8)
        for j in range(g * 64, min((g + 1) * 64, cols)):
            col = W[:, j]
            code = np.rint(col / eff_rows).clip(-8, 7).astype(np.int8)
            codes_full[:, j] = code
            deq = code.astype(np.float64) * eff_rows
            err = col - deq
            if j + 1 < cols:
                ratio = U[j, j + 1 :] / U[j, j]
                W[:, j + 1 :] -= err[:, None] * ratio[None, :]
    codes = np.ascontiguousarray(codes_full, dtype=np.int8)
    return quant.W4(
        codes=codes,
        scales=np.ascontiguousarray(scales, dtype=np.uint16),
        exponent=int(chosen),
    )
