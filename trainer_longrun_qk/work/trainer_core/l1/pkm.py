"""Learned product-key lookup, built only when T64_PKM is set.

Lample et al. 2019 (arXiv 1907.05242): the query is cut in two halves, each half is matched against its own book of
n sub-keys, and the best k of the k*k pairs pick from n*n entries. Pair search, per-head softmax and key init as in
Meta's released layer (facebookresearch/memory, lingua/product_key/memory.py). Values start at zero, so a trained
parent's output is unchanged (added beside, never in place: Kim and Jung, arXiv 2010.03881). Each value is 510 int8
numbers and one binary16 scale: one 512-byte card sector.

Author: tensor64-engram (Claude Sonnet 5.6), session 01QMN4wbBYWEmHxxRqcNkhRG.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import recipe_flags as RF

VALUE_WIDTH = 510
READ_CHUNK = 1024  # tokens at a time: only this many x reads x 510 floats are ever expanded, in either pass


def rounded(v, levels, dims):
    """v as integers in [-levels, levels] times one binary16 scale per slice over dims; gradient straight through."""
    d = v.detach()
    scale = (d.abs().amax(dims, keepdim=True) / levels).half().float()
    q = (d / torch.where(scale > 0, scale, torch.ones_like(scale))).round().clamp(-levels, levels) * scale
    return v + (q - d)


def int8_rows(v):
    """Per-row int8 with a binary16 scale, as the card file holds them."""
    return rounded(v, 127, -1)


class WeightedRows(torch.autograd.Function):
    """read[t] = sum_j weight[t, j] * rows[index[t, j]], with one gradient buffer for the rows.

    Not nn.Embedding(sparse=True) or a stored (tokens, reads, 510) tensor: an update reads about 4M entries
    (tensor64-training-infra, GPU-PRICE.md)."""

    @staticmethod
    def forward(ctx, rows, index, weight):
        ctx.save_for_backward(rows, index, weight)
        return torch.cat([torch.einsum("trd,tr->td", rows[i], w)
                          for i, w in zip(index.split(READ_CHUNK), weight.split(READ_CHUNK))])

    @staticmethod
    def backward(ctx, grad):
        rows, index, weight = ctx.saved_tensors
        to_rows, to_weight = torch.zeros_like(rows), torch.empty_like(weight)
        for i, w, g, out in zip(index.split(READ_CHUNK), weight.split(READ_CHUNK), grad.split(READ_CHUNK),
                                to_weight.split(READ_CHUNK)):
            out.copy_(torch.einsum("trd,td->tr", rows[i], g))
            to_rows.index_add_(0, i.flatten(), (g[:, None] * w[:, :, None]).flatten(0, 1))
        return to_rows, None, to_weight


class PKM(nn.Module):
    def __init__(self, width, *, owns_values=True, gated=False):
        super().__init__()
        n, heads, half = RF.PKM, RF.PKM_HEADS, RF.PKM_HALF
        self.width, self.n, self.heads, self.half = width, n, heads, half
        self.keys = nn.Parameter(torch.empty(heads, 2, n, half))
        if owns_values:
            self.values = nn.Parameter(torch.zeros(n * n, VALUE_WIDTH))
        outputs = heads * 2 * half
        self.query = nn.Linear(width, outputs, bias=not RF.PKM_BN)
        if RF.PKM_BN:  # not nn.BatchNorm1d: the trainer's state digest cannot hash its 0-d step counter
            self.norm_weight = nn.Parameter(torch.ones(outputs))
            self.norm_bias = nn.Parameter(torch.zeros(outputs))
            self.register_buffer("norm_mean", torch.zeros(outputs))
            self.register_buffer("norm_var", torch.ones(outputs))
        bound = 1 / math.sqrt(2 * half)
        nn.init.uniform_(self.keys, -bound, bound)
        nn.init.xavier_uniform_(self.query.weight)
        if self.query.bias is not None:
            nn.init.zeros_(self.query.bias)
        if gated:
            self.read_gate = nn.Linear(width, VALUE_WIDTH, bias=False)
            self.read_up = nn.Linear(VALUE_WIDTH, width, bias=False)
            nn.init.zeros_(self.read_gate.weight)
            nn.init.eye_(self.read_up.weight)  # start with the native padded readout
        # Slot-use counters since the last usage() call; not part of the checkpoint.
        for name in ("first", "picked"):
            self.register_buffer(name, torch.zeros(n * n, dtype=torch.int64), persistent=False)
        self.register_buffer("energy", torch.zeros(2, dtype=torch.float64), persistent=False)

    def normalise(self, q):
        train = self.training and len(q) > 1
        mean, var = self.norm_mean, self.norm_var
        if train and not torch.is_grad_enabled():  # a check pass must not move the running statistics
            mean, var = mean.clone(), var.clone()
        return F.batch_norm(q, mean, var, self.norm_weight, self.norm_bias, train, 0.1, 1e-5)

    def book(self):
        """The keys as the console holds them: int8, one scale per head for both books (quant/keyprec/NOTE.md)."""
        return rounded(self.keys, 127, (1, 2, 3)) if RF.PKM_KEY_INT8 else self.keys

    def matrix(self):
        """The query matrix as the console holds it. One scale per output row, so folding the batch norm's per-output
        gain in before or after rounding gives the same matrix."""
        w, bits = self.query.weight, RF.PKM_QUERY_BITS
        return rounded(w, 2 ** (bits - 1) - 1, -1) if bits else w

    def pick(self, q, k):
        """Best k entries per head: each half's best k first, then the best k of their sums."""
        q = q.view(len(q), self.heads, 2, self.half)
        scores = torch.einsum("bhsd,hskd->bhsk", q, self.book())
        m = min(k, self.n)
        top, at = scores.topk(m, dim=-1)
        best, where = (top[:, :, 0, :, None] + top[:, :, 1, None, :]).flatten(2).topk(k, dim=-1)
        return at[:, :, 0].gather(2, where // m) * self.n + at[:, :, 1].gather(2, where % m), best

    def forward(self, x, live, onto=None, *, values=None):
        """x (B, T, width) makes the query; the values are added to onto (x itself unless it is a later state).
        live: flat indices of the real tokens. Padding is neither read nor counted."""
        flat = x.flatten(0, 1)
        base = flat if onto is None else onto.flatten(0, 1)
        k = RF.PKM_READ or RF.PKM_KNN
        learning = self.training and torch.is_grad_enabled()
        if learning and RF.PKM_READ:
            raise RuntimeError("T64_PKM_READ is for scoring only")
        with torch.autocast(x.device.type, enabled=False):
            h = flat[live].float()
            normalized = F.rms_norm(h, (self.width,), eps=1e-5)
            q = F.linear(normalized, self.matrix(), self.query.bias)
            if RF.PKM_BN:
                q = self.normalise(q)
            index, score = self.pick(q, k)  # (tokens, heads, k), best first
            weight = score.softmax(-1)
            used, row = torch.unique(index, return_inverse=True)  # quantize only the rows read
            bank = self.values if values is None else values
            rows = bank[used]
            if RF.PKM_INT8:
                rows = int8_rows(rows)
            read = WeightedRows.apply(rows, row.flatten(1), weight.flatten(1))
            if hasattr(self, "read_gate"):
                read = self.read_up(read * (2 * self.read_gate(normalized).sigmoid()))
                # Match the amplitude of the residual this read joins, without training through its scale.
                residual = h if onto is None else base[live].float()
                read = read * residual.detach().square().mean(-1, keepdim=True).sqrt()
            else:
                residual = h
            if learning:
                with torch.no_grad():
                    size = self.n * self.n
                    self.first += torch.bincount(index[..., 0].flatten(), minlength=size)
                    self.picked += torch.bincount(index.flatten(), minlength=size)
                    self.energy += torch.stack((read.detach().square().sum(), residual.detach().square().sum()))
        add = F.pad(read, (0, self.width - read.shape[-1]))
        return base.index_add(0, live, add.to(base.dtype)).view_as(x)

    @torch.no_grad()
    def usage(self):
        """Slot use since the last call (Kim and Jung's top-1 and top-k use), then start over.

        use1 / usek: share of entries picked first / picked at all. eff1: perplexity of the first picks as a share
        of the entries, which stays informative when a long window has touched every entry once.
        """
        first = self.first.double()
        p = first / first.sum().clamp_min(1)
        out = dict(pkm_use1=float((self.first > 0).double().mean()), pkm_usek=float((self.picked > 0).double().mean()),
                   pkm_eff1=float((-(p * p.clamp_min(1e-300).log()).sum()).exp() / len(p)) if first.sum() else 0.0,
                   pkm_read_ratio=float((self.energy[0] / self.energy[1].clamp_min(1e-30)).sqrt()))
        self.first.zero_()
        self.picked.zero_()
        self.energy.zero_()
        return out
