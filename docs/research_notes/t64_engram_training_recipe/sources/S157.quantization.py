"""Scalar codebooks, per-embedding scales, and packed low-bit storage."""

import math
import numpy as np
import torch

CODEBOOKS = ("lloyd", "normal", "uniform", "uniform-zero")
SCALES = ("fitted", "rms", "maximum")
ALPHAS = [round(1 - 0.05 * i, 2) for i in range(15)]


def rms_scale(w):
    return (
        w.float()
        .square()
        .mean(-1, keepdim=True)
        .sqrt()
        .clamp_min(1e-12)
        .bfloat16()
        .float()
    )


@torch.no_grad()
def codebook(w, bits, method="lloyd", samples=4_000_000, iterations=60):
    if bits not in range(1, 9):
        raise ValueError("Precision must be between 1 and 8 bits.")
    k = 2**bits
    if method == "uniform":
        book = torch.linspace(-1, 1, k, device=w.device)
    elif method == "uniform-zero":
        if bits == 1:
            raise ValueError("The zero-centered variant requires at least two bits.")
        q = 2 ** (bits - 1) - 1
        book = torch.arange(-q, q + 1, device=w.device, dtype=torch.float32)
    elif method == "normal":
        p = torch.linspace(0.5 / k, 1 - 0.5 / k, k, device=w.device)
        book = torch.distributions.Normal(0.0, 1.0).icdf(p)
        book = book / book.abs().max()
        if bits == 2:
            book = torch.tensor([-1.0, -0.3186, 0.3186, 1.0], device=w.device)
    elif method == "lloyd":
        # Sample flattened components without allocating a full normalized
        # float32 copy of a large table.
        if w.numel() > samples:
            gen = torch.Generator().manual_seed(0)
            indices = torch.randint(0, w.numel(), (samples,), generator=gen).to(
                w.device
            )
            scale = rms_scale(w).flatten()
            z = w.flatten()[indices].float() / scale[indices // w.shape[1]]
        else:
            z = (w.float() / rms_scale(w)).flatten()
        book = torch.quantile(
            z, torch.linspace(0.5 / k, 1 - 0.5 / k, k, device=w.device)
        )
        for _ in range(iterations):
            ids = torch.bucketize(z, (book[1:] + book[:-1]) / 2)
            count = torch.bincount(ids, minlength=k).float()
            total = torch.bincount(ids, weights=z, minlength=k)
            book = (
                torch.where(count > 0, total / count.clamp_min(1), book).sort().values
            )
    else:
        raise ValueError(f"Unknown codebook: {method}")
    return book.bfloat16().sort().values.float()


def assign(w, book, scale):
    ids = torch.bucketize((w / scale).contiguous(), (book[1:] + book[:-1]) / 2)
    reconstruction = (book[ids] * scale).bfloat16().float()
    error = (reconstruction - w).square().sum(-1, keepdim=True)
    return ids, reconstruction, error


@torch.no_grad()
def quantize(w, book, scale="fitted"):
    shape = w.shape
    w = w.float().reshape(-1, shape[-1])
    book = book.float()
    top = w.abs().amax(-1, keepdim=True) / book.abs().max().clamp_min(1e-12)
    s = top.clamp_min(1e-12).bfloat16().float() if scale == "maximum" else rms_scale(w)
    ids, rec, error = assign(w, book, s)
    if scale == "fitted":
        for alpha in ALPHAS:
            candidate = (top * alpha).clamp_min(1e-12).bfloat16().float()
            ci, cr, ce = assign(w, book, candidate)
            better = ce < error
            s = torch.where(better, candidate, s)
            ids = torch.where(better, ci, ids)
            rec = torch.where(better, cr, rec)
            error = torch.minimum(error, ce)
    elif scale not in SCALES:
        raise ValueError(f"Unknown scale: {scale}")
    return ids.reshape(shape), rec.reshape(shape), s.reshape(*shape[:-1], 1)


def pack(codes, bits):
    x = np.asarray(codes, dtype=np.uint8).reshape(-1)
    if not 1 <= bits <= 8 or (len(x) and x.max() >= 2**bits):
        raise ValueError("Codes do not fit the requested precision.")
    x = np.pad(x, (0, (-len(x)) % 8)).reshape(-1, 8)
    words = np.zeros(len(x), dtype="<u8")
    for j in range(8):
        words |= x[:, j].astype(np.uint64) << np.uint64(j * bits)
    return words.view(np.uint8).reshape(-1, 8)[:, :bits].copy().reshape(-1)


def unpack(packed, bits, count):
    x = np.asarray(packed, dtype=np.uint8).reshape(-1, bits)
    words = np.zeros(len(x), dtype="<u8")
    for j in range(bits):
        words |= x[:, j].astype(np.uint64) << np.uint64(8 * j)
    codes = np.empty((len(x), 8), dtype=np.uint8)
    for j in range(8):
        codes[:, j] = (words >> np.uint64(bits * j)) & np.uint64(2**bits - 1)
    return codes.reshape(-1)[:count].copy()


def table_bytes(rows, width, bits, levels=None):
    if bits == 16:
        return rows * width * 2
    return math.ceil(rows * width / 8) * bits + 2 * rows + 2 * (levels or 2**bits)


@torch.no_grad()
def compress(w, bits, method="lloyd", scale="fitted", chunk=8192):
    if method == "uniform-zero" and scale != "maximum":
        raise ValueError("The zero-centered baseline uses --scale maximum.")
    book = codebook(w, bits, method)
    codes, scales = [], []
    for i in range(0, len(w), chunk):
        x = w[i : i + chunk].float()
        if method == "uniform-zero":
            q = 2 ** (bits - 1) - 1
            s = (x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / q).bfloat16().float()
            c = torch.round(x / s).clamp(-q, q).long() + q
        else:
            c, _, s = quantize(x, book, scale)
        codes.append(c.byte().cpu().numpy())
        scales.append(s.bfloat16().cpu())
    return dict(
        bits=bits,
        shape=list(w.shape),
        method=method,
        scale_method=scale,
        codes=torch.from_numpy(pack(np.concatenate(codes), bits)),
        scales=torch.cat(scales),
        codebook=book.bfloat16().cpu(),
    )


def decompress(packed, device="cpu"):
    rows, width = packed["shape"]
    ids = torch.from_numpy(
        unpack(packed["codes"].numpy(), packed["bits"], rows * width).astype(np.int64)
    )
    rec = (
        packed["codebook"].float()[ids.reshape(rows, width)] * packed["scales"].float()
    )
    return rec.bfloat16().to(device)


@torch.compiler.disable
def training_reconstruction(w, book, scale):
    # Preserve intermediate BF16 rounding when the backbone is compiled.
    return quantize(w.detach(), book, scale)[1]


class LowBitForward:
    """Quantize retrieved embeddings, passing straight-through gradients to BF16 weights."""

    def __init__(self, table, bits, method, scale):
        if method == "uniform-zero":
            raise ValueError(
                "The zero-centered baseline is available for post-training evaluation."
            )
        self.table, self.bits, self.method, self.scale = table, bits, method, scale
        self.book = codebook(table.weight.detach(), bits, method)
        self.handle = table.register_forward_hook(self.forward)

    def forward(self, module, inputs, output):
        w = output.float()
        q = training_reconstruction(w, self.book, self.scale)
        return (w + (q - w).detach()).to(output.dtype)

    def refit(self):
        self.book.copy_(codebook(self.table.weight.detach(), self.bits, self.method))

    def remove(self):
        self.handle.remove()
