"""Regression tests for deterministic synthetic retro sampling v2."""
import random, unittest
from training_material.sample_retro_persona_v2 import (
    sample_retro_pairs_v2, fingerprint_records,
)

class SamplingV2Tests(unittest.TestCase):
    def test_global_rng_does_not_affect_output(self):
        random.seed(4)
        one=list(sample_retro_pairs_v2(80))
        random.seed(124847)
        two=list(sample_retro_pairs_v2(80))
        self.assertEqual(one,two)
        self.assertEqual(fingerprint_records(80),fingerprint_records(80))
    def test_does_not_modify_global_rng(self):
        random.seed(8291);s=random.getstate()
        list(sample_retro_pairs_v2(128))
        self.assertEqual(s,random.getstate())
    def test_changes_by_seed(self):
        one=list(sample_retro_pairs_v2(128,seed=1996))
        two=list(sample_retro_pairs_v2(128,seed=1997))
        self.assertNotEqual(one,two)
    def test_invalid_size_rejected(self):
        with self.assertRaises(ValueError):list(sample_retro_pairs_v2(-1))
        with self.assertRaises(ValueError):list(sample_retro_pairs_v2(5,variation_count=33))
    def test_outputs_original_legacy_schema(self):
        rows=list(sample_retro_pairs_v2(10))
        for domain,q,a in rows:
            self.assertIsInstance(domain,str)
            self.assertTrue(q.strip())
            self.assertTrue(a.strip())
if __name__=="__main__":unittest.main()
