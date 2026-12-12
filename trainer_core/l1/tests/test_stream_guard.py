import numpy as np
import pytest

from trainer_core.l1.stream_guard import GuardPlan, prefixes, table, MATRIX, MATRICES, STRIPE
from benchmarks.n64.l1_w4_probe.generate import digest_prefixes


@pytest.mark.parametrize("config,size", [
    (GuardPlan(56), 10440), (GuardPlan(72), 6960),
    (GuardPlan(), 6960), (GuardPlan(split=True), 8120),
    (GuardPlan(final_only=True), 3480)])
def test_flat_rom_offsets(config, size):
    cube = np.random.default_rng(73).integers(256, size=(5,3,29,16,8), dtype=np.uint8)
    packed = table(cube, config)
    assert len(packed) == size
    offsets = set()
    for l in range(5):
        for i, name in enumerate(MATRICES):
            for e in range(29):
                for end in config.stops(name):
                    j = config.offset(l, e, name, end)
                    assert packed[j:j+8] == cube[l,i,e,end-1].tobytes()
                    offsets.add(j)
    assert sorted(offsets) == list(range(0, size, 8))


def test_generated_guard_matches_physical_fixture_formula():
    data = np.random.default_rng(12).integers(256, size=(3,MATRIX), dtype=np.uint8)
    got = prefixes(data)
    for row,values in zip(data,got):
        assert values.tobytes() == b"".join(digest_prefixes(row.tobytes()))


def test_single_byte_change_remains_visible_until_reset():
    rows = np.zeros((17,MATRIX), np.uint8)
    for j in range(16):  # alternating data and scales, all eight lanes
        rows[j+1,j*STRIPE + (1024 if j>=8 else 0) + j%8] ^= 1 << (j%8)
    got = prefixes(rows)
    for j,row in enumerate(got[1:]):
        diff = np.nonzero(np.any(row != got[0], axis=1))[0]
        assert diff.tolist()==list(range(j,16))
    # Two substitutions can cancel. Do not treat this as cryptographic integrity.
    cancel = np.zeros((2,MATRIX),np.uint8)
    cancel[1,[0,8]] = 73
    a,b = prefixes(cancel)
    assert np.array_equal(a,b)


def test_unaddressable_stops_cannot_alias_valid_data():
    for args in [(97,), (48,True), (True,), (0,), (96,True,True)]:
        with pytest.raises(ValueError):
            GuardPlan(*args)
    p = GuardPlan(split=True)
    for args in [(0,-1,"gate",12),(1,29,"down",16),(3,9,"up",15),
                 (5,0,"gate",12),(0,1,"g",12),(0,1,"up",True)]:
        with pytest.raises(ValueError):
            p.offset(*args)
    with pytest.raises(ValueError):
        prefixes(np.zeros((3,MATRIX-1),np.uint8))
