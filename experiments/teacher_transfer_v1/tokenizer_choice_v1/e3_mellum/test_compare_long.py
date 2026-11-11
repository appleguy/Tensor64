import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.compare_long import PANEL_SHA, compare

class TestLongCompare(unittest.TestCase):
    def test_deltas_and_binding(self):
        def doc(n): return {'panel_sha256':PANEL_SHA,'diagnostic_partial':False,'rows':391,'per_prompt':[{'index':i,'bytes':2,'nll_nats':n} for i in range(391)]}
        docs={(kind,seed,arm):doc(2 if arm=='c16' else 1) for kind,seed in [('seqkd',1996),('seqkd',1997),('seqkd',1998),('ce',1996)] for arm in ('p16','c16')}
        r=compare(docs)
        self.assertAlmostEqual(r['seqkd_se_c16_minus_p16_bpb'],0)
        self.assertAlmostEqual(r['seed1996_seqkd_minus_ce_bpb_by_tokenizer']['p16'],0)
        self.assertGreater(r['ce_only_seed1996_c16_minus_p16_bpb'],0)
        docs[('ce',1996,'p16')]=doc(1); docs[('ce',1996,'p16')]['per_prompt'][0]['bytes']=3
        with self.assertRaises(ValueError): compare(docs)
