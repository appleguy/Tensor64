from itertools import combinations

import pytest

from codesign.rdram_placer.falcon_w8_hybrid_placement import Slab, align, leftover, select


def test_tied_embedding_reread_changes_optimal_cart_choice():
    slabs = [Slab(0, 0, 0, 24, 512, 1), Slab(0, 1, 24, 24, 512, 1),
             Slab(1, 0, 48, 55, 1024, 3)]
    # Without the reread bonus, the body would win the command tiebreak.
    hot = select(slabs, 64)
    assert hot == slabs[:2]
    assert leftover(slabs, hot) == (1024, 3)
    assert leftover(slabs, slabs[2:]) == (1536, 3)


def test_exact_budgeted_subset_matches_bruteforce():
    slabs = [Slab(0, i, 16 * i, 16, 512, 1) for i in range(2)]
    slabs += [Slab(i, 0, i * 96, w, 512 * s, c)
              for i, (w, s, c) in enumerate([(18, 2, 2), (33, 2, 1), (62, 3, 6)], 1)]
    for budget in range(160):
        valid = [ss for k in range(len(slabs) + 1) for ss in combinations(slabs, k)
                 if sum(align(s.size) for s in ss) <= budget]
        chosen = select(slabs, budget)
        assert sum(align(s.size) for s in chosen) <= budget
        assert leftover(slabs, chosen) == min(leftover(slabs, ss) for ss in valid)


def test_reject_nonuniform_head_and_negative_capacity():
    head = Slab(0, 0, 0, 32, 512, 1)
    with pytest.raises(ValueError, match="uniform"):
        select([head, Slab(0, 1, 32, 32, 1024, 2)], 64)
    with pytest.raises(ValueError, match="nonnegative"):
        select([head], -1)


def test_pinned_encoder_is_separate_and_consumes_capacity(monkeypatch):
    from hashlib import sha256
    import struct

    from codesign.rdram_placer import falcon_w8_hybrid_placement as m

    rom, encoder = b"raw ROM", b"encode asset bytes"
    bank = bytearray(100)
    struct.pack_into(">2I", bank, 64, 80, 3)
    bank[80:83] = b"out"
    monkeypatch.setattr(m, "entries", lambda _: ())
    monkeypatch.setattr(m, "inventory", lambda _: [Slab(0, 0, 0, 32, 512, 1)])
    monkeypatch.setattr(m, "HELD_ROM_SHA", sha256(rom).hexdigest())
    monkeypatch.setattr(m, "ENCODER_BYTES", len(encoder))
    monkeypatch.setattr(m, "ENCODER_SHA", sha256(encoder).hexdigest())

    without = m.plan(bank, rom, 0, 64, full=True)
    assert "encoder" not in without and without["cart_slabs"] == 1
    exact = m.plan(bank, rom, 0, 64, encoder=encoder, full=True)
    extent = exact["encoder"]
    assert extent["cart_address"] == m.CART_START + 32
    assert extent["aligned_bytes"] == 32
    assert exact["spare_before_window_end_bytes"] == 0
    assert exact["cart_slabs"] == 0
    bigger = m.plan(bank, rom, 0, 96, encoder=encoder, full=True)
    assert bigger["placement"][0]["cart_address"] == m.CART_START + 64
    with pytest.raises(ValueError, match="exceed"):
        m.plan(bank, rom, 0, 63, encoder=encoder)
    with pytest.raises(ValueError, match="encoder size or SHA"):
        m.plan(bank, rom, 0, 96, encoder=encoder[::-1])
