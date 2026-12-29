"""Decision-level binding checks using small invented observations."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import unittest

from token_inputs import DEFAULT_BINDING, TokenInputs, native_groups


def example():
    return TokenInputs(
        description=dict(layers=1, experts=6, top_k=2),
        routes=({'phase': 3, 'layer': 0, 'position': 41, 'ids': [3, 5]},),
        phase_index=3, phase={}, attention_phase={}, score=dict(input=99),
        ring_price={}, physical={}, native=dict(input=99), placement=Path('unused'),
        attention_cart=(1024, 2048), head_cart=(2048, 3072), native_cart=(4096, 6144))


class InputsTest(unittest.TestCase):
    def test_startup_windows_preserve_destinations_and_nonzero_origins(self):
        from whole_v6 import compact
        def packet(start, ram=32):
            data = dict(offset=0, cart=128, ram=ram, valid_bytes=6, chooser={})
            return dict(bootstrap=True, role="lexicon", call_bytes=6, file_offset=start,
                        actions=[[0, "USE", 0, 0]], relocation="fixed", requests=[data])

        self.assertEqual(compact([]), [])
        window, = compact([packet(14), packet(20)])
        self.assertEqual((window["relocation"], window["file_offset"], window["rows"]),
                         ("window", 14, 2))
        self.assertIsNone(window["requests"][0]["lba"])
        for other in (packet(20, 64), packet(21)):
            original = [packet(14), other]
            self.assertEqual(compact(original), original)

    def test_startup_matches_deployed_loader(self):
        layout = json.loads(DEFAULT_BINDING.read_text())["native_layout"]
        inp = replace(example(), description=dict(sector_bytes=512), native_layout=layout)
        reads = inp.startup_reads(dict(calls=126, bytes=512556, pi_bytes=513536))
        self.assertEqual(reads[1], ("directory", "directory", 759477, 7723, 16))
        self.assertEqual(reads[-1], ("vocab.122", "vocab", 499712, 4096, 8))

    def test_startup_repeated_unaligned_reads(self):
        span = dict(role="lexicon", offset=14, bytes=6, repeat=2)
        layout = dict(image_bytes=26, startup=[span])
        inp = replace(example(), description=dict(sector_bytes=16), native_layout=layout)
        phase = dict(calls=2, bytes=12, pi_bytes=48)
        self.assertEqual(inp.startup_reads(phase), (
            ("lexicon.0", "lexicon", 14, 6, 2), ("lexicon.1", "lexicon", 20, 6, 1)))
        for key in phase:
            with self.subTest(key=key), self.assertRaises(ValueError):
                inp.startup_reads({**phase, key: phase[key] + 1})
        for change in [dict(offset=15), dict(offset=-1), dict(repeat=True),
                       dict(bytes=0), dict(role="embed")]:
            invalid = dict(layout, startup=[dict(span, **change)])
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(inp, native_layout=invalid).startup_reads(phase)

    def test_primary_only_lowering(self):
        from horizon_v6 import guest_plan
        nm = dict(jp_landing_arena=(1024, 1408), hp_second=(1024, 1280),
                  buffer=(2048, 2560))
        chosen = SimpleNamespace(state=SimpleNamespace(layout=((2048, 2304),)),
                                 audit=dict(index=0, rows=[dict(label='primary')]), waves=())
        self.assertEqual(guest_plan(nm, [(0, 'PI_ISSUE', 0, 0)], chosen)['candidate'], 'primary')
        with self.assertRaisesRegex(ValueError, 'ungranted landing'):
            guest_plan(nm, [(0, 'PI_ISSUE', 0, 1)], chosen)

    def test_ranks_belong_to_one_decision(self):
        inp = example()
        self.assertEqual(inp.ranked()[0]['ids'], [3, 5])
        for rows in ((), inp.routes * 2, (dict(inp.routes[0], ids=[5, 5]),),
                     (dict(inp.routes[0], phase=4),), (dict(inp.routes[0], ids=[5, 6]),)):
            with self.assertRaises(ValueError):
                replace(inp, routes=rows).ranked()

    def test_layouts_bound_by_actual_arena(self):
        nm = dict(jp_landing_arena=(1024, 1408), hp_second=(1024, 1280),
                  buffer=(2048, 2560))
        inp = replace(example(), offsets=(0, 128))
        envelopes, layouts = inp.landings(nm)
        self.assertEqual(layouts[1][1], ((2048, 2304), (1152, 1408)))
        self.assertEqual(envelopes[1], (1024, 1408))
        shifted = dict(nm, hp_second=(1152, 1408))
        self.assertEqual(inp.landings(shifted), (envelopes, layouts))
        auto = replace(inp, offsets=None)
        self.assertEqual(auto.landings(nm), auto.landings(shifted))
        self.assertEqual([x[1][1][0] for x in auto.landings(nm)[1]], [1024, 1088, 1152])
        self.assertEqual(len(replace(auto, landing_count=1).landings(nm)[1]), 1)
        with self.assertRaises(ValueError):
            inp.landings(dict(nm, hp_second=(960, 1216)))
        self.assertEqual(inp.memory(layouts[1][1])['native_cart'], [4096, 6144])
        for offsets in [(), (0, 0), (129,), (192,), (-64,)]:
            with self.assertRaises(ValueError):
                replace(inp, offsets=offsets).landings(nm)
        primary = replace(inp, landing_count=1, offsets=(0,))
        self.assertEqual(primary.landings(nm)[0], ((2048, 2304),))
        with self.assertRaises(ValueError):
            primary.memory(layouts[0][1])

    def test_changed_native_stream_and_link(self):
        inp = example()
        jobs = [dict(role='embed', layer=None, pi_bytes=512, sectors=1, valid_bytes=512,
                     skip=0, file_sector=i, file_offset=i*512, cart=4096, lba=100+i)
                for i in range(2)]
        envelope = dict(chunks=2, reads=1, sectors=2, sd=18, pi=9, reader=42, copy=8, wall=49)
        native = dict(inp.native, jobs=jobs, operator_envelopes={'embed': envelope})
        nm = dict(scratch=(8192, 10368), buffer=(12288, 13312))
        inp = replace(inp, native=native)
        scratch, rows = inp.native_sequence(nm)
        self.assertEqual(scratch, (8256, 10304))
        self.assertEqual([x['destination'] for x in rows], [12288, 12800])
        self.assertEqual(sum(sum(r['ticks'].values()) for r in rows), 49)
        with self.assertRaises(ValueError):
            replace(inp, score=dict(input=100)).native_sequence(nm)
        with self.assertRaises(ValueError):
            inp.native_sequence(dict(nm, scratch=(8192, 8704)))

    def test_multichunk_prerequisites(self):
        rows = [dict(object=op, before_operator=consumer) for op, consumer in (
            ('embed', 'norm'), ('embed', 'norm'), ('norm', 'q.0'), ('final', 'head'))]
        self.assertEqual(native_groups(rows), {'q.0': rows[:3], 'head': rows[3:]})
        with self.assertRaises(ValueError):
            native_groups([rows[2], rows[3], rows[2]])


if __name__ == '__main__':
    unittest.main()

# Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
