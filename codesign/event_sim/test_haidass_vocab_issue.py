"""Small exact controls for the Haidass vocabulary scheduling study."""
from dataclasses import replace
from itertools import product
import unittest

from .haidass_vocab_issue import (
    BAND, Head, Piece, execute, geometry, immediate, order, regroup,
)


def fixture():
    cart = 131072 - 16384
    bands = ((cart-BAND, 0, 0), (cart, BAND, 0), (cart+BAND, 2*BAND, 0))
    pieces = (
        Piece(BAND, 16384, cart, BAND, 1, 3, 0),
        Piece(BAND+16384, BAND-16384, 131072, BAND+16384, 1, 14, 0),
        Piece(2*BAND, BAND, cart+BAND, 2*BAND, 1, 16, 0),
    )
    return Head(pieces, (10, 2)*3, 3, (1, 2, 4), 0, bands, 58, ())


def exhaustive(pieces, cpu):
    """Try every legal sequence of foreground calls, including early delays."""
    def search(i, j, host, pi):
        if i == len(pieces) and j == len(cpu):
            return max(host, pi)
        choices = []
        if i < len(pieces) and j >= pieces[i].release:
            start = max(host, pi) + pieces[i].issue
            choices.append(search(i+1, j, start, start+pieces[i].wire))
        if j < len(cpu) and (i == len(pieces) or j < pieces[i].available):
            ready = pi if j%2 == 0 and pieces[i-1].available <= j else 0
            choices.append(search(i, j+1, max(host, ready)+cpu[j], pi))
        return min(choices)
    return search(0, 0, 0, 0)


class Vocabulary(unittest.TestCase):
    def setUp(self):
        self.h = fixture()

    def test_delayed_band_preserves_every_score(self):
        h = self.h
        self.assertEqual(immediate(h.pieces, h.cpu), h.stops)
        sparse,_ = execute(h, h.pieces, h.stops)
        self.assertEqual(sparse["wall"], 58)
        self.assertEqual(sparse["rsp_wait"], 7)
        stops,end = order(h.pieces, h.cpu)
        self.assertEqual(stops, (0, 2, 4))
        revised,_ = execute(h, h.pieces, stops)
        self.assertEqual(revised["wall"], end+h.sample)
        self.assertEqual(revised["wall"], revised["floor"])
        self.assertEqual(revised["wall"], 51)
        self.assertEqual(revised["drain"], 12)

    def test_complete_search_with_reader_dependencies(self):
        h = self.h
        for speed in product((1, 8, 19), repeat=3):
            for ready in (0, 2, 4):
                pieces = tuple(replace(p, wire=n, release=ready if i==2 else 0)
                               for i,(p,n) in enumerate(zip(h.pieces,speed)))
                stops,end = order(pieces, h.cpu)
                self.assertEqual(end, exhaustive(pieces, h.cpu))
                self.assertEqual(execute(h, pieces, stops)[0]["wall"], end+h.sample)

    def test_overlap_and_host_tax_charged_once(self):
        h = self.h
        stops,end = order(h.pieces, h.cpu)
        v,_ = execute(h, h.pieces, stops, tax=2, slow=50)
        self.assertEqual((v["joint"], v["joint_rsp"]), (24, 20))
        self.assertEqual(v["delay"], 12)
        self.assertEqual(v["wall"], end+h.sample+12+3*2)

    def test_reader_locks_whole_band_through_finish(self):
        h = self.h
        a,b,c = h.pieces
        h = replace(h, bands=h.bands[:2]+((c.cart, 0, 2),))
        with self.assertRaisesRegex(ValueError, "missing final reader"):
            geometry(h, (a,b,replace(c, dram=0)))
        content = (a,b,replace(c, dram=0, release=2))
        v,_ = execute(h, content, (0,1,4))
        self.assertEqual(v["fence"], 2)
        self.assertEqual(v["ring_peak"], 2*BAND)

    def test_short_and_early_rejected(self):
        h = self.h
        with self.assertRaisesRegex(ValueError, "early consumer"):
            execute(h, h.pieces, (0,3,4))
        with self.assertRaisesRegex(ValueError, "short table"):
            geometry(h, h.pieces[:2])
        with self.assertRaisesRegex(ValueError, "illegal raw PI"):
            geometry(h, (replace(h.pieces[0], size=16392),))

    def test_regroup_uses_old_wire_cost(self):
        h = self.h
        kept,raw = regroup(h.pieces, 65536, lambda n:(1, n), "blend")
        self.assertEqual([p.size for p in kept], [16384, 57856, 57856])
        self.assertEqual(sum(p.wire for p in kept), 33)
        self.assertEqual(sum(p.wire for p in raw), 2*BAND)
        geometry(h, kept)
        with self.assertRaisesRegex(ValueError, "ring wrap"):
            geometry(replace(h, bands=h.bands[:2]+((h.bands[2][0], 0, 0),)), kept)

    def test_cap_only_keeps_an_extra_cpu_issue(self):
        h = self.h
        kept,_ = regroup(h.pieces, 65536, lambda n:(1, n), "capped")
        self.assertEqual([p.size for p in kept][-2:], [65536, 512])
        self.assertEqual(sum(p.issue for p in kept), 4)
        self.assertEqual(sum(p.wire for p in kept), 33)
        geometry(h, kept)

    def test_page_and_wrap_never_merge(self):
        h = self.h
        a,b,c = h.pieces
        kept,_ = regroup((a,b,replace(c, dram=0)), 65536, lambda n:(1, n), "blend")
        self.assertEqual(kept[0].size, 16384)
        self.assertEqual(kept[1].end, 2*BAND)
        self.assertEqual(kept[2].dram, 0)


if __name__ == "__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.220
