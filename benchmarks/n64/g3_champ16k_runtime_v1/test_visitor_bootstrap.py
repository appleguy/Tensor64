"""Source-bound visitor bootstrap checks against the selected sustained guest."""
import os
import unittest
from pathlib import Path

from stage_visitor_guest import stage

HERE = Path(__file__).resolve().parent

class VisitorBootstrapTest(unittest.TestCase):
    def test_visitor_uses_live_history_and_releases_norm_source(self):
        base = os.environ.get('T64_VISITOR_BASE')
        if not base:
            self.skipTest('set T64_VISITOR_BASE to the sustained build used by the visitor builder')
        guest = Path(base) / 'source/benchmarks/n64/e2e_decoder_v1/main.c'
        driver = (HERE / 'visitor_guest_driver.inc').read_text()
        result = stage(guest.read_text(), driver)
        bootstrap = result.split('int main(void) {', 1)[1]
        self.assertNotIn('load_asset("prompts.bin"', bootstrap)
        self.assertIn('sd_ids=visitor_sd_history;', result)
        self.assertLess(bootstrap.index('rdf32be((const uint8_t *)norms_raw'), bootstrap.index('free(norms_raw);\n#else'))
        self.assertIn('if (!engram_norms) { free(norms_raw); goto failed; }', bootstrap)
        self.assertIn('if (!visitor_guest_configure()) goto failed;', bootstrap)

if __name__ == '__main__':
    unittest.main()
