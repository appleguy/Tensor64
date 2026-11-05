"""Experimental host attention cache; not a deployment ABI or RSP oracle."""
from .attention_scalar_v2 import attention


class AttentionCache:
    """One layer's rotated K/V, indexed by strictly increasing absolute positions."""

    def __init__(self):
        self.positions, self.keys, self.values = [], [], []

    def append_and_attend(self, q, k, v, positions):
        pos = list(positions)
        if not pos or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in pos):
            raise ValueError('invalid positions')
        if any(a >= b for a, b in zip(pos, pos[1:])) or (self.positions and pos[0] <= self.positions[-1]):
            raise ValueError('positions must increase')
        if not k or len(k) != len(v) or (self.keys and len(k) != len(self.keys)):
            raise ValueError('invalid cache heads')
        if any(len(head) != len(pos) for bank in (k, v) for head in bank):
            raise ValueError('invalid chunk length')
        keys = [[list(row) for row in head] for head in k]
        values = [[list(row) for row in head] for head in v]
        if self.keys:
            keys = [old + new for old, new in zip(self.keys, keys)]
            values = [old + new for old, new in zip(self.values, values)]
        all_positions = self.positions + pos
        output = attention(q, keys, values, pos, all_positions)
        self.positions, self.keys, self.values = all_positions, keys, values
        return output
