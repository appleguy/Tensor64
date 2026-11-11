import json
import unittest
from dataclasses import replace

from codesign.tick_e2e.codec import dumps, loads
from codesign.tick_e2e.event_ir import Event, FixedPointFormat, Graph


class NumericsMetadataTest(unittest.TestCase):
    def test_roundtrip_and_validation(self):
        event = Event('gate', 'router_gate', (), ('cpu',), 'router',
                      service_ref='gate_f32', unit='VR4300 FPU', number_format='f32')
        graph = Graph((event,), complete=True)
        self.assertEqual(loads(dumps(graph)), graph)
        with self.assertRaises(ValueError):
            Graph((replace(event, number_format=' '),))

    def test_fixed_point_roundtrip_and_legacy(self):
        fmt = FixedPointFormat(True, 16, 8, 0, 'nearest_ties_even', 'saturate')
        event = Event('gate', 'router_gate', (), ('cpu',), 'router',
                      service_ref='gate', number_format='q8.8', fixed_point=fmt)
        graph = Graph((event,), complete=True)
        self.assertEqual(loads(dumps(graph)), graph)
        old = json.loads(dumps(graph))
        del old['events'][0]['fixed_point']
        self.assertIsNone(loads(json.dumps(old)).events[0].fixed_point)
        for changes in ({'storage_bits': 0}, {'zero_point': 32768},
                        {'signed': 1}, {'rounding': 'unspecified'}, {'overflow': 'unknown'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(fmt, **changes)
        with self.assertRaises(ValueError):
            Graph((replace(event, fixed_point='q8.8'),))
        old['events'][0]['fixed_point'] = {'signed': True}
        with self.assertRaises(ValueError):
            loads(json.dumps(old))
