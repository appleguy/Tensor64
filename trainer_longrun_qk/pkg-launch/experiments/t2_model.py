"""T2 dense hybrid for unpadded, document-packed Pyra token streams."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.varlen import varlen_attn

WIDTH = 512
VOCAB_SIZE = 16_384
HEAD_DIM = 64
ROTARY_DIM = 32
LEX_ROWS = 1_048_576
LEX_WIDTH = 64
PARAMETERS = 335_273_824


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        return super().forward(x.float()).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(WIDTH, 2 * 1408, bias=False)
        self.down = nn.Linear(1408, WIDTH, bias=False)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


def rotate_prefix(x, cos, sin):
    left, right, tail = x.split((ROTARY_DIM // 2, ROTARY_DIM // 2,
                                 HEAD_DIM - ROTARY_DIM), dim=-1)
    rotated = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
    return torch.cat((rotated.to(x.dtype), tail), dim=-1)


class PackedAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkvg = nn.Linear(WIDTH, (8 + 4 + 4) * HEAD_DIM + 8, bias=False)
        self.q_norm = RMSNorm(HEAD_DIM, eps=1e-5)
        self.k_norm = RMSNorm(HEAD_DIM, eps=1e-5)
        self.out = nn.Linear(8 * HEAD_DIM, WIDTH, bias=False)

    def forward(self, x, cos, sin, cu_seqlens, max_seqlen):
        q, k, v, gate = self.qkvg(x.squeeze(0)).split((512, 256, 256, 8), dim=-1)
        q = rotate_prefix(self.q_norm(q.view(-1, 8, HEAD_DIM)), cos, sin)
        k = rotate_prefix(self.k_norm(k.view(-1, 4, HEAD_DIM)), cos, sin)
        v = v.reshape(-1, 4, HEAD_DIM).contiguous()
        heads = varlen_attn(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            window_size=(-1, 0), enable_gqa=True,
        )
        return self.out((heads * gate.sigmoid().unsqueeze(-1)).flatten(1)).unsqueeze(0)


class LexicalMemory(nn.Module):
    # Fixed independent n-gram hashes. Distinct row ranges make the four banks disjoint.
    SEEDS = (0x243F6A88, 0x13198A2E, 0x03707344, 0x299F31D0)
    MULTIPLIERS = (0x1E35A7BD, 0x5BD1E995, 0x27D4EB2D, 0x165667B1)

    def __init__(self):
        super().__init__()
        self.banks = nn.Embedding(4 * LEX_ROWS, LEX_WIDTH)
        self.banks.weight._no_weight_decay = True
        self.gates = nn.Linear(WIDTH, 4, bias=False)
        self.out = nn.Linear(4 * LEX_WIDTH, WIDTH, bias=False)
        nn.init.normal_(self.banks.weight, std=0.02)

    def addresses(self, ids, cu_seqlens):
        tokens = ids.squeeze(0).to(torch.int32)
        time = torch.arange(tokens.numel(), device=ids.device, dtype=torch.int32)
        # Derive lexical history from the same boundaries as the two packed mixers.
        # Use a sentinel slot for the terminal offset.
        starts = time.new_zeros(tokens.numel() + 1)
        starts.scatter_(0, cu_seqlens.long(), cu_seqlens)
        age = time - starts[:-1].cummax(dim=0).values
        padded = F.pad(tokens, (4, 0))
        indices, valid = [], []
        for bank, (seed, multiplier) in enumerate(zip(self.SEEDS, self.MULTIPLIERS)):
            order = bank + 2
            mixed = seed
            for offset in range(order - 1, -1, -1):
                shifted = padded[4 - offset:4 - offset + tokens.numel()]
                mixed = (mixed ^ shifted) * multiplier
            # Widen only the mask: the low 17 bits still select the original row.
            row = (mixed ^ (mixed >> 16)) & (LEX_ROWS - 1)
            indices.append(row + bank * LEX_ROWS)
            valid.append(age >= order - 1)
        return torch.stack(indices, dim=-1), torch.stack(valid, dim=-1)

    def forward(self, x, ids, cu_seqlens):
        addresses, visible = self.addresses(ids, cu_seqlens)
        gates = self.gates(x.squeeze(0)).sigmoid() * visible
        values = self.banks(addresses).to(gates.dtype) * gates.unsqueeze(-1)
        return self.out(values.flatten(1)).unsqueeze(0)


class Block(nn.Module):
    def __init__(self, index, recurrent_factory):
        super().__init__()
        self.attention = (index + 1) % 4 == 0
        self.mixer_norm = RMSNorm(WIDTH, eps=1e-5)
        self.ffn_norm = RMSNorm(WIDTH, eps=1e-5)
        self.ffn = SwiGLU()
        if self.attention:
            self.mixer = PackedAttention()
        else:
            self.mixer = recurrent_factory(
                hidden_size=WIDTH, expand_v=1.0, head_dim=HEAD_DIM, num_heads=8,
                num_v_heads=8, mode="chunk", use_short_conv=True, conv_size=4,
                conv_bias=False, layer_idx=index,
            )

    def forward(self, x, cos, sin, cu_seqlens, max_seqlen):
        h = self.mixer_norm(x)
        if self.attention:
            mixed = self.mixer(h, cos, sin, cu_seqlens, max_seqlen)
        else:
            mixed, _, _ = self.mixer(h, cu_seqlens=cu_seqlens, use_cache=False)
        x = x + mixed
        return x + self.ffn(self.ffn_norm(x))


class T2(nn.Module):
    def __init__(self, recurrent_factory):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE, WIDTH)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(i, recurrent_factory) for i in range(16))
        self.lexical = LexicalMemory()
        self.norm = RMSNorm(WIDTH, eps=1e-5)
        self.register_buffer(
            "inv_freq", 10_000.0 ** (-torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM),
            persistent=False,
        )

    def forward(self, input_ids, positions, cu_seqlens, max_seqlen):
        """Return final normalized hidden states. Project with F.linear(h, embed.weight).

        The caller supplies contiguous packed int32 CUDA offsets from 0 to T,
        document-local int64 positions, and the longest segment (at most 512).
        CUDA training uses outer BF16 autocast with FP32 master parameters.
        """
        angles = positions.squeeze(0).float()[:, None, None] * self.inv_freq
        cos, sin = angles.cos(), angles.sin()
        x = self.embed(input_ids)
        for index, block in enumerate(self.blocks):
            x = block(x, cos, sin, cu_seqlens, max_seqlen)
            if index == 3:
                x = x + self.lexical(x, input_ids, cu_seqlens)
        return self.norm(x)


def build(device):
    """Construct the 335.27M T2 with the installed upstream GDN-2 layer."""
    from fla.layers.gdn2 import GatedDeltaNet2

    return T2(GatedDeltaNet2).to(device=device, dtype=torch.float32)
