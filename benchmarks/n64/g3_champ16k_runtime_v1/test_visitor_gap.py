import struct

from build_visitor_demo import compact_group_gap, moe

count, width = 2, 384
expert = moe.expert_size(width)
shared = 64
first = 64
first_expert = first + shared
second = first_expert + count * expert + 256
second_expert = second + shared
blob = bytearray(second_expert + count * expert)
blob[:16] = moe.MAGIC + struct.pack('>II', 2, count)
struct.pack_into('>IIII', blob, 16, first, shared, first_expert, expert)
struct.pack_into('>IIII', blob, 32, second, shared, second_expert, expert)
blob[first:first_expert + count * expert] = b'\x55' * (shared + count * expert)
blob[second:] = b'\xaa' * (shared + count * expert)
out = compact_group_gap(blob, count, width, 128)
for (lo, hi), (new_lo, new_hi) in zip(moe.read_ranges(blob, count, width)[1:],
                                        moe.read_ranges(out, count, width)[1:]):
    assert blob[lo:hi] == out[new_lo:new_hi]
for invalid in (1, 320):
    try:
        compact_group_gap(blob, count, width, invalid)
    except ValueError:
        pass
    else:
        raise AssertionError('invalid gap accepted')
blob[first_expert + count * expert] = 1
try:
    compact_group_gap(blob, count, width, 64)
except ValueError:
    pass
else:
    raise AssertionError('nonzero gap accepted')
print('visitor gap compaction PASS')
