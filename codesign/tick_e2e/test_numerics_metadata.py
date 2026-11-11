import unittest
from dataclasses import replace

from codesign.tick_e2e.codec import dumps, loads
from codesign.tick_e2e.event_ir import Event, Graph


class NumericsMetadataTest(unittest.TestCase):
    def test_roundtrip_and_validation(self):
        event = Event('gate', 'router_gate', (), ('cpu',), 'router',
                      service_ref='gate_f32', unit='VR4300 FPU', number_format='f32')
        graph = Graph((event,), complete=True)
        self.assertEqual(loads(dumps(graph)), graph)
        with self.assertRaises(ValueError):
            Graph((replace(event, number_format=' '),))
