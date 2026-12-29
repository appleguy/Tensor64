"""Independent, full-sequence PyTorch reference for the two-pass routed body."""
from dataclasses import dataclass, replace
from operator import index as integer_index

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 16384
    width: int = 512
    q_heads: int = 8
    kv_heads: int = 8
    head_dim: int = 64
    dense_width: int = 1024
    expert_width: int = 512
    experts: int = 16
    top: int = 4
    lexical_rank: int = 32
    bigrams: int = 65536
    trigrams: int = 16384
    hash_rows: int = 32768
    hash_rank: int = 64
    pkm_heads: int = 4
    half_keys: int = 512
    half_dim: int = 64
    picks: int = 8
    value_width: int = 510
    attention: str = "haidass"
    max_seq_len: int = 512  # PC reference limit.
    pkm_query_half_layernorm: bool = False
    pkm_placement: str = "early"

    @classmethod
    def haidass(cls, **changes):
        return replace(cls(), **changes)

    @classmethod
    def v6(cls, **changes):
        return replace(cls(q_heads=12, kv_heads=4, attention="plain"), **changes)

    @classmethod
    def plain(cls, **changes):
        return replace(cls(kv_heads=2, attention="plain"), **changes)

    @classmethod
    def console(cls, layout="haidass"):
        """Select an attention layout with a fixed 128-token prompt-plus-reply cap."""
        profiles = {"haidass": cls.haidass, "v6": cls.v6, "plain": cls.plain}
        if layout not in profiles:
            raise ValueError(f"Unknown console attention layout: {layout!r}")
        return profiles[layout](max_seq_len=128)


def norm(width):
    return nn.RMSNorm(width, eps=1e-5)


class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate_up = nn.Linear(width, hidden * 2, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Attention(nn.Module):
    def __init__(self, cfg, *, entry=False):
        super().__init__()
        self.head_dim = cfg.head_dim
        self.q_heads, self.kv_heads = cfg.q_heads, cfg.kv_heads
        self.q_dim = cfg.q_heads * cfg.head_dim
        self.kv_dim = cfg.kv_heads * cfg.head_dim
        self.haidass = cfg.attention == "haidass"
        if self.haidass:
            channels = self.q_dim + 2 * self.kv_dim
            self.qkv = nn.Linear(cfg.width, channels, bias=False)
            self.canon = nn.Parameter(torch.zeros(channels, 3))
            self.q_norm = norm(cfg.head_dim)
            self.k_norm = norm(cfg.head_dim)
            self.head_gate = nn.Linear(cfg.width, cfg.q_heads, bias=False)
            self.value_mix = None if entry else nn.Parameter(torch.full((2,), .5))
        else:
            self.q = nn.Linear(cfg.width, self.q_dim, bias=False)
            self.k = nn.Linear(cfg.width, self.kv_dim, bias=False)
            self.v = nn.Linear(cfg.width, self.kv_dim, bias=False)
        self.out = nn.Linear(self.q_dim, cfg.width, bias=False)

    def canon_qkv(self, qkv, positions):
        # The lag masks reject both left padding and tokens across a document start.
        f = qkv.float()
        lag1 = F.pad(f[:, :-1], (0, 0, 1, 0)) * (positions >= 1).unsqueeze(-1)
        lag2 = F.pad(f, (0, 0, 2, 0))[:, :f.size(1)] * (positions >= 2).unsqueeze(-1)
        current, one, two = self.canon.float().unbind(-1)
        return (f + f * current + lag1 * one + lag2 * two).to(qkv.dtype)

    def forward(self, x, mask, rope, positions, v0=None):
        cos, sin = rope
        rope_dim = cos.size(-1) * 2

        def heads(t, count):
            return t.unflatten(-1, (count, self.head_dim)).transpose(1, 2)

        def rotate(t):
            a, b = t[..., :rope_dim].float().chunk(2, dim=-1)
            rotated = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(t.dtype)
            return torch.cat((rotated, t[..., rope_dim:]), dim=-1)

        if self.haidass:
            q, k, v = self.canon_qkv(self.qkv(x), positions).split(
                (self.q_dim, self.kv_dim, self.kv_dim), dim=-1
            )
        else:
            q, k, v = self.q(x), self.k(x), self.v(x)
        q, k, v = heads(q, self.q_heads), heads(k, self.kv_heads), heads(v, self.kv_heads)
        if self.haidass:
            q = self.q_norm(q.float()).to(q.dtype)
            k = self.k_norm(k.float()).to(k.dtype)
            if self.value_mix is None:
                v0 = v
            else:
                own, first = self.value_mix.float().unbind()
                v = (own * v.float() + first * v0.float()).to(v.dtype)
        copies = self.q_heads // self.kv_heads
        y = F.scaled_dot_product_attention(
            rotate(q), rotate(k).repeat_interleave(copies, dim=1),
            v.repeat_interleave(copies, dim=1), attn_mask=mask,
        ).transpose(1, 2)
        if self.haidass:
            gate = self.head_gate(x).float().sigmoid().to(y.dtype)
            y = y * gate.unsqueeze(-1)
        return self.out(y.flatten(-2)), v0


class Block(nn.Module):
    def __init__(self, cfg, *, routed, entry=False):
        super().__init__()
        self.attn_norm = norm(cfg.width)
        self.attn = Attention(cfg, entry=entry)
        self.ffn_norm = norm(cfg.width)
        self.top = cfg.top
        if routed:
            self.experts = nn.ModuleList(
                SwiGLU(cfg.width, cfg.expert_width) for _ in range(cfg.experts)
            )
            self.routers = nn.ModuleList(nn.Linear(cfg.width, cfg.experts, bias=False) for _ in range(2))
        else:
            self.dense = SwiGLU(cfg.width, cfg.dense_width)

    def forward(self, x, mask, rope, positions, v0=None, visit=None):
        delta, v0 = self.attn(self.attn_norm(x), mask, rope, positions, v0)
        x = x + delta
        hidden = self.ffn_norm(x)
        if visit is None:
            return x + self.dense(hidden), None, v0
        probs = self.routers[visit](hidden).float().softmax(dim=-1)
        weights, ids = probs.topk(self.top, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        flat = hidden.flatten(0, 1)
        indices = ids.flatten(0, 1)
        weights = weights.flatten(0, 1)
        result = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            rows, slots = torch.where(indices == i)
            values = expert(flat[rows]) * weights[rows, slots, None].to(flat.dtype)
            result = result.index_add(0, rows, values.to(result.dtype))

        # T1 computes per-layer balance over consecutive two-row populations.
        selected = torch.zeros_like(probs).scatter(-1, ids, 1.)
        terms = [
            (p.mean((0, 1)) * s.mean((0, 1))).sum() * probs.size(-1)
            for p, s in zip(probs.split(2), selected.split(2), strict=True)
        ]
        return x + result.reshape_as(x), torch.stack(terms).mean(), v0


class LexicalMemory(nn.Module):
    """Trainable rows for fixed unique token tuples supplied at construction."""

    def __init__(self, cfg, bigrams, trigrams):
        super().__init__()
        self.vocab = cfg.vocab
        for name, keys, count, order in (
            ("bi", bigrams, cfg.bigrams, 2), ("tri", trigrams, cfg.trigrams, 3)
        ):
            keys = torch.as_tensor(keys)
            if (keys.shape != (count, order) or keys.dtype != torch.long
                    or ((keys < 0) | (keys >= cfg.vocab)).any()):
                raise ValueError(f"Expected {count} valid int64 {order}-gram tuples")
            code = keys[:, 0]
            for col in range(1, order):
                code = code * cfg.vocab + keys[:, col]
            code = code.sort().values
            if (code[1:] == code[:-1]).any():
                raise ValueError(f"Duplicate {order}-gram")
            self.register_buffer(name + "_keys", code)
            setattr(self, name + "_values", nn.Embedding(count, cfg.lexical_rank))
        self.up = nn.Linear(cfg.lexical_rank, cfg.width, bias=False)
        self.gate = nn.Linear(cfg.width, cfg.lexical_rank, bias=False)
        self.norm = norm(cfg.width)

    @staticmethod
    def lookup(query, valid, keys, values):
        row = torch.searchsorted(keys, query).clamp_max(keys.numel() - 1)
        return values(row) * ((keys[row] == query) & valid).unsqueeze(-1)

    def rows(self, ids, positions):
        prev = F.pad(ids[:, :-1], (1, 0))
        prev2 = F.pad(prev[:, :-1], (1, 0))
        bigram = prev * self.vocab + ids
        trigram = prev2 * self.vocab ** 2 + bigram
        return (
            self.lookup(bigram, positions >= 1, self.bi_keys, self.bi_values)
            + self.lookup(trigram, positions >= 2, self.tri_keys, self.tri_values)
        )

    def forward(self, x, ids, positions):
        return self.up(self.rows(ids, positions) * torch.sigmoid(self.gate(self.norm(x))))


class HashedLexicalMemory(nn.Module):
    """Two bigram heads followed by two trigram heads, each with its own table."""

    # Fixed affine hashes over a prime field, then reduce to the table size.
    # Coefficients apply to tokens from newest to oldest; the first is an offset.
    PRIME = 2_147_483_647
    HASHES = (
        (2, (1_157_779_125, 374_557_139, 2_014_035_799)),
        (2, (915_675_187, 1_477_260_311, 619_782_431)),
        (3, (1_755_725_051, 957_211_261, 1_892_438_213, 413_589_743)),
        (3, (808_042_903, 1_290_415_007, 598_745_273, 1_063_688_561)),
    )

    def __init__(self, cfg):
        super().__init__()
        if min(cfg.hash_rows, cfg.hash_rank) < 1:
            raise ValueError("Invalid hashed lexical table shape")
        self.size = cfg.hash_rows
        self.rank = cfg.hash_rank
        self.tables = nn.ModuleList(nn.Embedding(self.size, self.rank) for _ in self.HASHES)
        width = len(self.HASHES) * self.rank
        self.up = nn.Linear(width, cfg.width, bias=False)
        self.gate = nn.Linear(cfg.width, width, bias=False)
        self.norm = norm(cfg.width)

    def rows(self, ids, positions):
        prev = F.pad(ids[:, :-1], (1, 0))
        prev2 = F.pad(prev[:, :-1], (1, 0))
        history = ids, prev, prev2
        heads = []
        for table, (order, coefficients) in zip(self.tables, self.HASHES, strict=True):
            valid = positions >= order - 1
            code = coefficients[0] + sum(
                coeff * token[valid]
                for coeff, token in zip(coefficients[1:], history[:order], strict=True)
            )
            # Look up only surviving tuples. Token ID zero is a valid tuple member.
            values = table(code.remainder(self.PRIME).remainder(self.size))
            heads.append(values.new_zeros((*ids.shape, self.rank)).index_put((valid,), values))
        return torch.cat(heads, dim=-1)

    def forward(self, x, ids, positions):
        return self.up(self.rows(ids, positions) * torch.sigmoid(self.gate(self.norm(x))))


class ProductMemory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads, self.half_dim = cfg.pkm_heads, cfg.half_dim
        self.size, self.picks = cfg.half_keys, cfg.picks
        self.query_half_layernorm = cfg.pkm_query_half_layernorm
        self.query_norm = norm(cfg.width)
        self.query = nn.Linear(cfg.width, self.heads * 2 * self.half_dim, bias=False)
        self.keys = nn.Parameter(torch.randn(self.heads, 2, self.size, self.half_dim) * self.half_dim ** -.5)
        self.values = nn.Embedding(self.size ** 2, cfg.value_width)
        self.gate_norm = norm(cfg.width)
        self.gate = nn.Linear(cfg.width, cfg.value_width, bias=False)
        self.up = nn.Linear(cfg.value_width, cfg.width, bias=False)

    def select(self, query):
        scores = torch.einsum("...hsd,hsnd->...hsn", query.float(), self.keys.float())
        best, half_ids = scores.topk(self.picks, dim=-1)
        pair_scores = best[..., 0, :, None] + best[..., 1, None, :]
        score, pair = pair_scores.flatten(-2).topk(self.picks, dim=-1)
        left = half_ids[..., 0, :].gather(-1, pair // self.picks)
        right = half_ids[..., 1, :].gather(-1, pair % self.picks)
        return score, left * self.size + right

    def read(self, x):
        query = self.query(self.query_norm(x)).unflatten(-1, (self.heads, 2, self.half_dim))
        if self.query_half_layernorm:
            query = F.layer_norm(query.float(), (self.half_dim,), eps=1e-5)
        scores, rows = self.select(query)
        # Full-sequence reference gather: B*T*heads*picks*value_width elements.
        # At T=128 and B=1 this is 7.97 MiB in FP32, before weighted products
        # or autograd storage. A decode implementation can reduce a token at a time.
        values = self.values(rows)
        return (scores.softmax(-1).to(values.dtype).unsqueeze(-1) * values).sum(-2).mean(-2)

    def inject(self, x, read):
        return self.up(read * torch.sigmoid(self.gate(self.gate_norm(x))))


class RecurrentMoE(nn.Module):
    """Return (logits, unscaled router auxiliary loss, eight per-visit terms).

    tokens and resets have shape [batch, time], without padding. A true reset
    starts a new document. The first token of each row always starts one.
    """

    def __init__(self, cfg=Config(), *, lexical_keys=None, lexical_hash=False, pkm=False):
        super().__init__()
        if cfg.pkm_placement not in ("early", "late", "early+late"):
            raise ValueError(f"Unknown PKM placement: {cfg.pkm_placement!r}")
        self.pkm_sites = frozenset(cfg.pkm_placement.split("+"))
        rope_dim = cfg.head_dim // 2 if cfg.attention == "haidass" else cfg.head_dim
        if (cfg.attention not in ("haidass", "plain") or not 1 <= cfg.max_seq_len <= 512
                or min(cfg.q_heads, cfg.kv_heads, rope_dim) < 1 or cfg.q_heads % cfg.kv_heads
                or rope_dim % 2 or not 1 <= cfg.top <= cfg.experts
                or not 1 <= cfg.picks <= cfg.half_keys or min(cfg.bigrams, cfg.trigrams) < 1):
            raise ValueError("Invalid head, routing, or memory configuration")
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        nn.init.normal_(self.embed.weight, std=.02)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)
        self.head.weight = self.embed.weight
        self.max_seq_len = cfg.max_seq_len
        self.entry = Block(cfg, routed=False, entry=True)
        self.core = nn.ModuleList(Block(cfg, routed=True) for _ in range(4))
        self.exit = Block(cfg, routed=False)
        self.final_norm = norm(cfg.width)
        self.pass_vectors = nn.Parameter(torch.zeros(2, cfg.width))
        self.entry_gate_norm = norm(cfg.width)
        self.entry_gate = nn.Linear(cfg.width, cfg.width, bias=False)
        if lexical_hash and lexical_keys is not None:
            raise ValueError("Choose exact or hashed lexical memory")
        self.lexical = None
        if lexical_hash:
            self.lexical = HashedLexicalMemory(cfg)
        elif lexical_keys is not None:
            self.lexical = LexicalMemory(cfg, *lexical_keys)
        self.pkm = ProductMemory(cfg) if pkm else None
        self.register_buffer(
            "rope_rates", 10000. ** (-torch.arange(0, rope_dim, 2).float() / rope_dim),
            persistent=False,
        )

    def generation_budget(self, prompt_ids, max_new_ids=None):
        """Validate the formatted prompt length and return the allowed decode steps.

        A scorer must call this before decoding and charge every emitted ID,
        including a stop ID or the final prediction it never feeds back.
        With no requested cap, return all remaining positions.
        """
        prompt_ids = integer_index(prompt_ids)
        if not 1 <= prompt_ids <= self.max_seq_len:
            raise ValueError(f"Prompt must contain 1 to {self.max_seq_len} IDs")
        remaining = self.max_seq_len - prompt_ids
        if max_new_ids is None:
            return remaining
        max_new_ids = integer_index(max_new_ids)
        if max_new_ids < 0:
            raise ValueError("Requested generation cannot be negative")
        if max_new_ids > remaining:
            raise ValueError(f"Requested generation exceeds the remaining {remaining} IDs")
        return max_new_ids

    def forward(self, tokens, resets=None, *, lexical=None, pkm=None, pkm_sites=None):
        """Optionally restrict PKM to a subset of the configured sites for evaluation."""
        lexical = self.lexical is not None if lexical is None else lexical
        pkm = self.pkm is not None if pkm is None else pkm
        if (lexical and self.lexical is None) or (pkm and self.pkm is None):
            raise ValueError("Requested memory was not constructed")
        sites = self.pkm_sites if pkm_sites is None else frozenset(pkm_sites)
        if not sites <= self.pkm_sites:
            raise ValueError("Requested PKM site was not configured")
        early = pkm and "early" in sites
        late = pkm and "late" in sites
        if tokens.ndim != 2 or not tokens.numel() or tokens.dtype != torch.long:
            raise ValueError("Expected nonempty [batch, time] int64 tokens")
        if tokens.size(1) > self.max_seq_len:
            raise ValueError(f"Sequence exceeds {self.max_seq_len} tokens")
        if resets is None:
            resets = torch.zeros_like(tokens, dtype=torch.bool)
        if resets.shape != tokens.shape or resets.dtype != torch.bool:
            raise ValueError("Expected boolean resets with the same shape as tokens")
        index = torch.arange(tokens.size(1), device=tokens.device)
        starts = torch.where(resets, index, 0).cummax(dim=-1).values
        positions = index - starts
        same_doc = starts.unsqueeze(-1) == starts.unsqueeze(-2)
        mask = (same_doc & (index[:, None] >= index))[..., None, :, :]
        angles = positions[:, None, :, None] * self.rope_rates.float()
        rope = angles.cos(), angles.sin()

        entry, _, v0 = self.entry(self.embed(tokens), mask, rope, positions)
        if lexical:
            entry = entry + self.lexical(entry, tokens, positions)
        x = entry + self.pass_vectors[0]
        aux = []
        for block_index, block in enumerate(self.core):
            x, term, _ = block(x, mask, rope, positions, v0, visit=0)
            aux.append(term)
            if early and block_index == 1:
                early_read = self.pkm.read(x)
        x = x + self.pass_vectors[1] + entry * torch.sigmoid(self.entry_gate(self.entry_gate_norm(x)))
        if early:
            x = x + self.pkm.inject(x, early_read)
        for block_index, block in enumerate(self.core):
            x, term, _ = block(x, mask, rope, positions, v0, visit=1)
            aux.append(term)
            if late and block_index == 1:
                late_read = self.pkm.read(x)
        if late:
            x = x + self.pkm.inject(x, late_read)
        x, _, _ = self.exit(x, mask, rope, positions, v0)
        terms = torch.stack(aux)
        return self.head(self.final_norm(x)), terms.mean(), terms
