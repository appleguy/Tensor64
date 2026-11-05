"""Synthetic PyTorch test fixtures, independent of mutable training sources.

These specify the tested host behavior; they do not bind a trained checkpoint.
"""
import torch


def hash_multipliers(order, head, seed=0):
    def mix64(x):
        mask = (1 << 64) - 1
        x = (x + 0x9e3779b97f4a7c15) & mask
        x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
        x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
        return x ^ (x >> 31)
    state = mix64(((seed << 16) & ((1 << 64) - 1)) ^ (order << 8) ^ head)
    result = []
    for i in range(order + 1):
        state = mix64((state + i) & ((1 << 64) - 1))
        result.append((state & 0xffffffff) | 1)
    return tuple(result)


def engram_v2_indices(tokens, orders, heads, rows, vocab, left=None, seed=0):
    batch, length = tokens.shape
    result = []
    for order, count in zip(orders, rows):
        prefix = torch.full((batch, order - 1), vocab, dtype=torch.int64)
        if left is not None and left.shape[1]:
            take = min(order - 1, left.shape[1])
            prefix[:, -take:] = left[:, -take:]
        context = torch.cat((prefix, tokens), dim=1)
        by_head = []
        for head in range(heads):
            multipliers = hash_multipliers(order, head, seed)
            h = torch.zeros_like(tokens)
            for i in range(order):
                h ^= (context[:, i:i + length] * multipliers[i]) & 0xffffffff
            h ^= h >> 15
            h = (h * multipliers[-1]) & 0xffffffff
            h ^= h >> 13
            by_head.append(h % count)
        result.append(by_head)
    return result


def expert_positions(flat, experts, static=False):
    # Count earlier occurrences using an independent tensor formulation.
    return torch.nn.functional.one_hot(flat, experts).cumsum(0).gather(1, flat[:, None]).flatten() - 1


SYNTHETIC_CONFIG = dict(n_groups=5, n_physical_layers=2, loops_per_group=[2] * 5,
                        loops=2, route_mode='per_layer', kv_share_loops=True,
                        engram_after_step=0, use_engram=False, engram_v2={})
