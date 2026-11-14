import unittest
from pathlib import Path
import stage_hooks as s

class Hooks(unittest.TestCase):
    def test_observer_preserved_and_sites_forwarded(self):
        root = Path('/Volumes/NVM/Tensor64-Private/working/b-7bk-19-2-recovered-fixtures-20261113')
        for arm in ('off', 'on'):
            f = root / ('build-' + arm) / 'g5l2/source/benchmarks/n64/e2e_decoder_v1/x5v6_chain.h'
            raw = f.read_text()
            out = s.transform(raw)
            self.assertIn('W7_CHAIN_OBSERVE(event, id, detail);', out)
            self.assertIn('L9_CHAIN_HOOK(event, id, detail);', out)
            self.assertIn('L9_OBSERVE(W7_EDGE_SHARED_ISSUE, k, 0)', out)
            with self.assertRaises(ValueError): s.transform(out)
    def test_drift_fails(self):
        with self.assertRaises(ValueError): s.transform('no anchor')

if __name__ == '__main__': unittest.main()
