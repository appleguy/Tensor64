import json
import unittest
from pathlib import Path

from codesign.tick_e2e import rsp_pairing_physical_screen as s

JSON = Path(__file__).with_name('rsp_pairing_physical_screen.json')


class PairingScreen(unittest.TestCase):
    def test_json_matches_capture(self):
        self.assertEqual(json.loads(JSON.read_text()), json.loads(json.dumps(s.screen())))

    def test_ares_profile_mostly_consistent(self):
        sm = json.loads(JSON.read_text())['summary']['ares_registers_v1']
        self.assertGreater(1 - sm['contradicted'] / sm['cases'], 0.85)

    def test_conservative_profile_worse(self):
        sm = json.loads(JSON.read_text())['summary']
        self.assertGreater(sm['conservative_v1']['contradicted'], sm['ares_registers_v1']['contradicted'])


if __name__ == '__main__':
    unittest.main()
