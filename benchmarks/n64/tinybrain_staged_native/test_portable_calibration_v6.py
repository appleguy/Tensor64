"""The ordinary V6 reader can load its route-free calibrated input."""
import json
from pathlib import Path
import unittest

from planner_producer import _Position
from token_inputs import TokenInputs
from token_mixed import calibrated
from token_v6 import Token
import shape_cases


HERE = Path(__file__).resolve().parent
ROOT = HERE / 'development/v6'
CAL = ROOT / 'calibration'


class PortableCalibrationTest(unittest.TestCase):
    def test_real_reader_inputs_and_route_boundary(self):
        config = json.loads((ROOT / 'tinybrain-search.json').read_text())
        timed, lane, binding = (ROOT / config[k] for k in ('timed', 'lane', 'binding'))
        spec = json.loads(binding.read_text())
        self.assertNotIn('routes', spec)
        inp = TokenInputs.deployed(timed, lane, routes=(), binding=binding, offsets=None)
        self.assertEqual(inp.routes, ())
        self.assertEqual(len(inp.physical['phases']), 3)
        self.assertEqual(inp.native['input'], inp.score['input'])
        positioned = _Position(**vars(inp), position=config['options']['position'])
        reader = Token(timed, lane, ROOT / config['link'], inputs=positioned)
        self.assertTrue(reader.prices)
        self.assertTrue(calibrated(timed)[1])
        shape = shape_cases.v6_model(inp.description, json.loads((lane / 'shape_v6_binding.json').read_text()))
        self.assertEqual(shape['layers'], inp.description['layers'])
        self.assertTrue(json.loads((lane / 'shape_v6_grant.json').read_text())['windows'])
        self.assertTrue(json.loads((ROOT / config['score']).read_text())['baseline']['captures'])


if __name__ == '__main__':
    unittest.main()

# Author · console integration review · Codex GPT-6 · session ID unavailable
