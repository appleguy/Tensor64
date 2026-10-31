import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class IntegratedContract(unittest.TestCase):
    def test_guest_trace_pairs_are_exactly_matched(self):
        fixture = load('route_fixture', HERE / 'fixture.py')
        manifest = fixture.make_manifest()
        self.assertEqual(manifest['traces']['clustered'],
                         [[r, t] for r in range(4) for t in range(300)])
        self.assertEqual(manifest['traces']['divergent'],
                         [[r, t] for t in range(300) for r in range(4)])
        self.assertEqual(sorted(manifest['traces']['clustered']),
                         sorted(manifest['traces']['divergent']))
        self.assertEqual(len(set(map(tuple, manifest['traces']['clustered']))), 1200)
        self.assertNotEqual(manifest['traces']['clustered'], manifest['traces']['divergent'])

    def test_guest_has_four_matched_pi_rsp_conditions(self):
        guest = (HERE / 'guest.c').read_text()
        header = (HERE / 'route_locality.h').read_text()
        for marker in ('RLP_GROUPED_SERIAL', 'RLP_GROUPED_OVERLAP',
                       'RLP_INTERLEAVED_SERIAL', 'RLP_INTERLEAVED_OVERLAP'):
            self.assertIn(marker, header)
        self.assertIn('RLP_RUN_TILES', guest)
        self.assertIn('rlp_expected_fnv[index]', guest)
        self.assertIn('rlp_expected_input_fnv[index]', guest)
        self.assertIn('bounded_pi()', guest)
        self.assertIn('--ares-full-smoke', (HERE / 'build.py').read_text())


if __name__ == '__main__':
    unittest.main()
