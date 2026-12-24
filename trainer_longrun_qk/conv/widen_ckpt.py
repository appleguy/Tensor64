"""Widen the memory-table rows of an N1 Lightning checkpoint: widen_ckpt.py IN.ckpt OUT.ckpt [--width 64]

The features are the 8 banks' rows side by side, so old feature b*32+j becomes b*W+j. New row values are drawn
N(0, 0.02) like a fresh table; new key, value and filter columns are zero, so outputs do not change. Optimizer
state: the new columns get zeros (Muon momentum, AdamW moments, RowAdam m and v); step counts are kept.
checkpoint["n1"]["identity"] is left alone for the caller's lineage step.
Trainer side: T64_ENGRAM_WIDTH (engram-width.patch).
Author: tensor64-engram (Claude Sonnet 5.6), session 01QMN4wbBYWEmHxxRqcNkhRG.
"""
import argparse
import os

import torch

BANKS, OLD = 8, 32
TABLE = "model.engram.rows.weight"
KEY, VALUE, FILTER = "model.engram.key.weight", "model.engram.value.weight", "model.engram.filter"


def columns(x, width):
    """Spread the last axis (8 banks of 32) to 8 banks of `width`; the new places are zero."""
    y = x.new_zeros((*x.shape[:-1], BANKS, width))
    y[..., :OLD] = x.reshape(*x.shape[:-1], BANKS, OLD)
    return y.flatten(-2)


def widen(c, width, seed=3, chunk=1 << 20, match=False):
    sd = c["state_dict"]
    rows = sd[TABLE]
    assert rows.shape[1] == OLD and width > OLD, "rows are not 32 wide, or the new width is not larger"
    # the optimizer state is matched by shape, so these shapes must be theirs alone
    matrix, taps = tuple(sd[KEY].shape), tuple(sd[FILTER].shape)
    assert matrix[1] == BANKS * OLD and taps == (4, BANKS * OLD), (matrix, taps)
    assert sorted(k for k, v in sd.items() if tuple(v.shape) == matrix) == [KEY, VALUE], "another matrix has the memory's shape"
    assert [k for k, v in sd.items() if tuple(v.shape) == taps] == [FILTER], "another tensor has the filter's shape"
    found = {matrix: 0, taps: 0}
    for optimizer in c["optimizer_states"]:
        for state in optimizer["state"].values():
            for name, value in list(state.items()):
                if torch.is_tensor(value) and tuple(value.shape) in found:
                    state[name] = columns(value, width)
                    found[tuple(value.shape)] += 1
    assert found[matrix] in (2, 4) and found[taps] in (1, 2), f"unexpected optimizer state for the memory: {found}"
    for name in (KEY, VALUE, FILTER):
        sd[name] = columns(sd[name], width)
    g = torch.Generator().manual_seed(seed)

    def table(x, fill):
        y = x.new_zeros((len(x), width))
        y[:, :OLD] = x
        if fill:
            for s in range(0, len(y), chunk):
                if not match:
                    y[s:s + chunk, OLD:].normal_(std=.02, generator=g)
                    continue
                # each row's new values at that row's own trained size (GradMax, arXiv 2201.05125: new units
                # scaled to the existing units' norm); rows never hit stay near 0.02
                y[s:s + chunk, OLD:].normal_(generator=g).mul_(x[s:s + chunk].pow(2).mean(1, keepdim=True).sqrt())
        return y

    sd[TABLE] = table(rows, True)
    sparse = c["n1"]["sparse"]
    for k in ("m", "v"):
        sparse[k] = table(sparse[k], False)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--match", action="store_true", help="new row values at each row's own rms, not N(0, 0.02)")
    a = ap.parse_args()
    assert not os.path.exists(a.dst), "output exists"
    c = widen(torch.load(a.src, map_location="cpu", mmap=True, weights_only=False), a.width, match=a.match)
    torch.save(c, a.dst + ".tmp")
    os.replace(a.dst + ".tmp", a.dst)
    print(f"table {tuple(c['state_dict'][TABLE].shape)}, key {tuple(c['state_dict'][KEY].shape)}, wrote {a.dst}")


if __name__ == "__main__":
    main()
