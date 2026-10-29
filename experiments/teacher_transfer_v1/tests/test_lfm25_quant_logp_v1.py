import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lfm25_distillation_quant_panel_v1 import compare, compare_logp


class CompareFullLogpTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.panel=self.root/'panel.json'
        self.ref_rows=self.root/'ref.jsonl'
        self.cand_rows=self.root/'candidate.jsonl'
        self.ref_logp=self.root/'ref.logp'
        self.cand_logp=self.root/'candidate.logp'
        self.out=self.root/'result.json'
        self.vocab=80
        self.reference=[]
        self.candidate=[]
        for shift in (0.0,0.03):
            logits=-np.arange(self.vocab,dtype=np.float64)/8.0
            logits[1]+=shift
            probs=np.exp(logits-logits.max());probs/=probs.sum()
            self.reference.append(np.log(probs).astype('<f4'))
            cand_logits=logits.copy();cand_logits[3]+=0.02
            cand_probs=np.exp(cand_logits-cand_logits.max());cand_probs/=cand_probs.sum()
            self.candidate.append(np.log(cand_probs).astype('<f4'))
        docs=[{'sample_id':'a','teacher_tokens':1,'utf8_bytes':8},
              {'sample_id':'b','teacher_tokens':1,'utf8_bytes':10}]
        self.panel.write_text(json.dumps({'role':'train','documents':docs,'requests_sha256':'fixture'}))
        self._write_rows(self.ref_rows,self.reference)
        self._write_rows(self.cand_rows,self.candidate)
        self._write_logp(self.ref_logp,self.reference)
        self._write_logp(self.cand_logp,self.candidate)

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def _write_rows(path,arrays):
        with path.open('w') as f:
            for i,logp in enumerate(arrays):
                f.write(json.dumps({'window_id':'ab'[i],'token_index':0,'gold_teacher_id':1,
                    'gold_nll_nats':float(-logp[1])})+'\n')

    def _write_logp(self,path,arrays):
        with path.open('wb') as f:
            f.write(b'T64LP001'+struct.pack('<IQ',self.vocab,len(arrays)))
            for array in arrays:f.write(array.tobytes())

    def run_compare(self):
        return compare_logp(self.panel,self.ref_rows,self.cand_rows,self.ref_logp,self.cand_logp,self.out,
            eos_id=79,reference_model_sha256='ref',candidate_model_sha256='candidate',
            quant_type='Q6_K',llama_cpp_revision='fixture')

    def test_full_distribution_metrics_and_bpb(self):
        result=self.run_compare()
        self.assertEqual(result['positions'],2)
        self.assertGreater(result['kl_bf16_to_quant_nats_per_position']['mean'],0)
        self.assertAlmostEqual(result['retention']['top1_match_rate'],1.0)
        bands=result['teacher_mass']['reference_rank_bands_mean_top1_2to32_33to64_tail']
        self.assertEqual(len(bands),4)
        self.assertAlmostEqual(sum(bands),1.0,places=6)
        self.assertGreater(result['teacher_mass']['reference_own_top64']['mean'],result['teacher_mass']['reference_own_top32']['mean'])
        self.assertEqual(len(result['per_position']),2)
        self.assertEqual(result['eos_id'],79)
        self.assertEqual(json.loads(self.out.read_text())['schema'],'lfm25-quant-full-logp-panel-v1')

    def test_existing_jsonl_comparator_remains_compatible(self):
        panel=self.root/'old-panel.json';ref=self.root/'old-ref.jsonl';cand=self.root/'old-candidate.jsonl';out=self.root/'old-result.json'
        panel.write_text(json.dumps({'role':'train','documents':[{'sample_id':'x','teacher_tokens':1,'utf8_bytes':10}]}))
        base={'window_id':'x','token_index':0,'gold_teacher_id':1,'gold_nll_nats':math.log(2)*10}
        ref.write_text(json.dumps(base)+'\n')
        cand_row=dict(base);cand_row['gold_nll_nats']+=math.log(2)*0.05
        cand.write_text(json.dumps(cand_row)+'\n')
        result=compare(panel,ref,cand,out)
        self.assertAlmostEqual(result['delta_bpb'],0.005)

    def test_logp_shape_mismatch_rejected(self):
        bad=self.root/'bad.logp'
        with bad.open('wb') as f:
            f.write(b'T64LP001'+struct.pack('<IQ',self.vocab-1,2))
            f.write(np.zeros((2,self.vocab-1),dtype='<f4').tobytes())
        with self.assertRaisesRegex(ValueError,'shape mismatch'):
            compare_logp(self.panel,self.ref_rows,self.cand_rows,self.ref_logp,bad,self.out,79,'ref','cand','Q6_K','fixture')

    def test_score_rows_must_follow_panel_order(self):
        rows=[json.loads(x) for x in self.cand_rows.read_text().splitlines()]
        self.cand_rows.write_text(''.join(json.dumps(x)+'\n' for x in reversed(rows)))
        with self.assertRaisesRegex(ValueError,'order does not match'):
            self.run_compare()


if __name__=='__main__':
    unittest.main()
