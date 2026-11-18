import random

from experiments.t64_quality.replay_d640_mixed_q15 import recode_i3


def test_recode_signed_values_and_tile_order():
    rng = random.Random(640)
    tiles = [[[rng.randrange(-4,4) for c in range(64)] for r in range(8)] for _ in range(3)]
    packed = bytes(sum((((tile[r][c+j]+4)>>bit)&1) << (7-j) for j in range(8))
                   for tile in tiles for c in range(0,64,8) for bit in range(3) for r in range(8))
    widened = recode_i3(packed)
    assert len(widened) == 768
    for i, tile in enumerate(tiles):
        for r, row in enumerate(tile):
            for c, expected in enumerate(row):
                p = i*256 + (c//4)*16 + r*2
                word = int.from_bytes(widened[p:p+2], 'big')
                assert ((word>>(4*(c%4)))&15)-8 == expected
