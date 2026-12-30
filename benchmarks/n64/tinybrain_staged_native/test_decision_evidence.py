"""Small, independent examples for the decision and hardware comparators."""
from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from decision_evidence import (challenge, check_dense, check_observed, measured,
                               verify_selection, winner)
from token_inputs import TokenInputs, cart_spans, decision_inputs, decision_options


def example(offsets=(0, 64)):
    rows = [dict(label=hex(offset), windows=[[0, 64], [128+offset, 192+offset]],
                 metrics=dict(row_change=4-i), wall=100, program='fixed',
                 issues=[True], delta=-4*i) for i, offset in enumerate(offsets)]
    audit = dict(rows=rows, index=len(rows)-1, status='OPTIMAL', truncated=False,
                 prices=dict(wall=1, row_change=4))
    actions = [(0,'PI_ISSUE',0,0), (1,'PI_ISSUE',0,1), (0,'USE',0,0), (1,'USE',0,1)]
    wave = dict(role='head', layer=0, packets=[{}, {}], actions=actions)
    return dict(audit=audit, waves=[wave], memory={})


class DecisionEvidenceTest(unittest.TestCase):
    def test_time_precedes_sensitivity_and_timeout_retains_incumbent(self):
        from codesign.tick_e2e.joint_horizon import select_rows
        a = example((0, 64, 128))['audit']
        rows = a['rows']
        for row in rows:
            row['early'] = True
        timing = dict(windows=rows[1]['windows'], issues=[True], margin_ticks=3)

        def pick(budget=1.):
            result = select_rows(rows, a['prices'], budget, timing=timing)
            self.assertEqual(result['status'], 'OPTIMAL' if budget else 'UNKNOWN')
            return winner(result)

        # The last row wins on proxy counts. Equality and the exact margin
        # leave the existing second row in place.
        self.assertIs(pick(), rows[1])
        rows[2]['wall'] -= 3
        self.assertIs(pick(), rows[1])
        rows[2]['wall'] -= 1
        self.assertIs(pick(), rows[2])
        rows[0]['wall'] = 95
        rows[0]['metrics']['row_change'] = 100000
        self.assertIs(pick(), rows[0])
        self.assertIs(pick(0.), rows[1])
        timing['margin_ticks'] = -1
        with self.assertRaisesRegex(ValueError, 'timing'):
            pick()
        with self.assertRaisesRegex(ValueError, 'incumbent'):
            select_rows(rows, a['prices'], 1., timing=dict(timing, issues=[False]))

    def test_verifier_rejects_proxy_promotion(self):
        a = example()['audit']
        a['timing'] = dict(incumbent=0, margin_ticks=0)
        with self.assertRaisesRegex(ValueError, 'timing margin'):
            winner(a)
        a['index'] = 0
        self.assertIs(winner(a), a['rows'][0])

    def test_costs_selection_and_fallback(self):
        audit = example()['audit']
        self.assertEqual(winner(audit)['label'], '0x40')
        audit['index'] = 0
        with self.assertRaisesRegex(ValueError, 'enumeration'):
            winner(audit)
        audit['status'] = 'UNKNOWN'
        self.assertEqual(winner(audit)['label'], '0x0')
        audit['rows'][0]['metrics']['row_change'] += 1
        with self.assertRaisesRegex(ValueError, 'costs'):
            winner(audit)

    def test_actual_order_and_layout(self):
        doc = example()
        row = winner(doc['audit'])
        verify_selection(row['windows'], row, doc['waves'])
        with self.assertRaisesRegex(ValueError, 'layout'):
            verify_selection(doc['audit']['rows'][0]['windows'], row, doc['waves'])
        doc['waves'][0]['actions'][1:3] = reversed(doc['waves'][0]['actions'][1:3])
        with self.assertRaisesRegex(ValueError, 'order'):
            verify_selection(row['windows'], row, doc['waves'])

    def test_better_omitted_candidate(self):
        wide = example()
        challenge(wide, wide)
        with self.assertRaisesRegex(ValueError, 'by 4 modeled units'):
            challenge(example((0,)), wide)
        with self.assertRaisesRegex(ValueError, 'different demand'):
            challenge(dict(wide, memory={'changed': True}), wide)

    def test_physical_reversal_and_schedule_mismatch(self):
        def arm(offset, total):
            phase = dict(input=8, output=7, sd_calls=0, sd_bytes=0, calls=2, pi_bytes=128, ticks=4,
                         atpi=dict(pi=0, overlap=0), joint=dict(pi=2, overlap=1))
            r = dict(physical=True, ids=dict(stop=1, steps=1, total=total),
                     hz=1000, state=dict(error=0, quiesced=1), packed=dict(lba=5),
                     landings=2, phases=[{}, dict(ticks=total-4), phase], offset=offset)
            return dict(captures={'one': dict(result=r)})
        score = dict(matched=True, run_mismatches=[], phases=[], baseline=arm(0, 8),
                     selected=arm(64, 7))
        args = example(), dict(homes=dict(jp_landing_arena=(128, 256))), score, dict(image_lba=5)
        measured(*args)
        score['selected'] = arm(64, 10)
        with self.assertRaisesRegex(ValueError, '2.000 ms'):
            measured(*args)
        score['selected']['captures']['one']['result']['phases'][2]['joint']['overlap'] = 0
        with self.assertRaisesRegex(ValueError, 'issue profile'):
            measured(*args)

    def test_cart_sizes_follow_packet_geometry(self):
        matrix = dict(bands=2, padded_bytes=512, valid_bytes=318, rows=16, first_lba=8)
        tail = dict(lba=6, padded_bytes=512, valid_bytes=67, row=0, rows=3)
        model = dict(image='x', sector_bytes=512, layers=1, attention=[dict(q=matrix)],
                     attention_order=['q'], head=[tail])
        grants = dict(attention=(512, 2048), head=(2048, 3072), native=(0, 512))
        spans = cart_spans(model, grants)
        self.assertEqual(spans['attention'], (512, 1536))
        self.assertEqual(spans['head'], (2048, 2560))
        export = dict(image='x', memory={k+'_cart': v for k, v in spans.items()})
        q = [dict(source=512+i*512, lba=8+i, bytes=512, valid=318, row=i*16, rows=16)
             for i in range(2)]
        h = dict(source=2048, lba=6, bytes=512, valid=67, row=0, rows=3)
        waves = [dict(layer=0, role='q', packets=q), dict(role='head', packets=[h])]
        check_dense(model, export, waves)
        h['valid'] = 512
        with self.assertRaisesRegex(ValueError, 'head demand'):
            check_dense(model, export, waves)
        for window in ((512, 1024), (0, 1536)):
            with self.assertRaises(ValueError):
                cart_spans(model, dict(grants, attention=window))

    def test_independent_read_only_binding_round_trip(self):
        band = dict(bands=1, first_lba=8, valid_bytes=512, padded_bytes=512)
        shape = dict(roles=dict(up=band), packets=[dict(role='up', index=0, row=0)])
        model = dict(image='x', sector_bytes=512, layers=1, experts=1, top_k=1,
                     attention=[dict(q=band)], head=[band], expert_layers=[shape])
        route = dict(layer=0, position=1, phase=2, ids=[0])
        packet = dict(lba=8, role='up', row=0, bytes=512, valid=512)
        wave = dict(kind='rolling', layer=0, rank=0, expert=0, packets=[packet])
        base = dict(model=dict(packed='x', position=1, input=8), waves=[wave])
        spec = dict(placement='policy', service='service', native='native', physical='empty',
                    attention='attention', ring='ring', routes='routes',
                    cart=dict(attention=[0, 512], head=[512, 1024], native=[1024, 1536]))
        run = dict(captures=dict(one=dict(result=dict(phases=[{}, dict(ring={}), {}]))))
        low, high = 0x80010000, 0x80010100
        claim = dict(arena=[low, high], occupied=[[0x80000000, low], [high, 0x80800000]],
                     charge=high-low)
        files = {'source/binding.json': spec, 'source/arena.json': claim,
                 't/routes': dict(positions=[route]), 't/service': run,
                 't/native': dict(phases={'2': dict(input=8, jobs=[])}),
                 't/attention': dict(serial=run), 't/empty': {},
                 't/ring': dict(rolling=run, baseline=run)}

        def load():
            with patch.object(Path, 'read_text', lambda p: json.dumps(files[str(p)])):
                return TokenInputs.deployed(Path('t'), Path('lane'), description=model,
                                            binding=Path('source/binding.json'))

        layout = [[0x80100000, 0x80110000], [0x80200000, 0x80210000]]
        ordinary = load()
        spec['read_only_reservation'] = 'arena.json'
        admitted = load()
        self.assertEqual(admitted.read_only_occupied[-1], (high, 0x80800000))
        export = dict(layout=layout, memory=admitted.memory(layout))
        self.assertEqual(export['memory'], dict(ordinary.memory(layout), read_only_arena=[low, high]))
        check_observed(load(), base, export)
        with self.assertRaisesRegex(ValueError, 'binding differs'):
            check_observed(ordinary, base, export)
        spec['read_only_reservation'] = claim
        check_observed(load(), base, export)
        stale = dict(export['memory'], read_only_arena=[low+16, high+16])
        with self.assertRaisesRegex(ValueError, 'binding differs'):
            check_observed(load(), base, dict(export, memory=stale))
        for bad in (dict(claim, charge=128), dict(claim, occupied=claim['occupied'][:1]),
                    dict(claim, occupied=[[0x80000000, low-1], [high, 0x80800000]]),
                    dict(claim, occupied=[[0x80000000, 0x80800000]]), None):
            spec['read_only_reservation'] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load()

    def test_routed_band_from_actual_expert(self):
        matrix = dict(bands=1, first_lba=10, valid_bytes=700, padded_bytes=1024)
        shape = dict(roles=dict(up=matrix), packets=[dict(role='up', index=0, row=0)])
        model = dict(image='x', sector_bytes=512, layers=1, experts=3, top_k=1,
                     expert_layers=[shape])
        route = dict(layer=0, position=5, phase=2, ids=[2])
        inp = TokenInputs(model, (route,), 2, {}, {}, {}, {}, {}, dict(input=8, jobs=[]),
                          Path('unused'), (0, 512), (512, 1024), (1024, 2048))
        export = dict(layout=[0, 1], memory=inp.memory([0, 1]))
        packet = dict(lba=14, role='up', row=0, bytes=1024, valid=700)
        wave = dict(kind='rolling', layer=0, rank=0, expert=2, packets=[packet])
        base = dict(model=dict(packed='x', position=5, input=8), waves=[wave])
        check_observed(inp, base, export)
        with self.assertRaisesRegex(ValueError, 'observed ranks'):
            check_observed(replace(inp, routes=(dict(route, ids=[1]),)), base, export)
        opts = decision_options().parse_args(['t', 'l', 'o'])
        self.assertIsNone(opts.all_offsets)
        self.assertIs(decision_inputs(None, None, inp, None, opts.all_offsets), inp)
        self.assertIsNone(decision_inputs(None, None, inp, None, True).offsets)


if __name__ == '__main__':
    unittest.main()

# Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
