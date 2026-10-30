"""Professional-only selection contract; synthetic fixtures, no inference."""
import copy
import importlib.util
from pathlib import Path
import unittest

P=Path(__file__).resolve().parents[1]/'lfm25_expert_quant_v1.py'
S=importlib.util.spec_from_file_location('eq', P)
q=importlib.util.module_from_spec(S); S.loader.exec_module(q)
M='LiquidAI/LFM2.5-8B-A1B-Base'; H='a'*64

class PublishedOnly(unittest.TestCase):
    def setUp(self):
        source=q.SOURCES[M]
        self.prov={'source_model':M,'source_revision':source['revision'],
          'source_safetensors_sha256':source['weights_sha256'],
          'cpu_generated_same_source_reference':{'sha256':source['bf16_sha256']},
          'local_candidate':{'sha256':H,'bytes':999},
          'upstream_candidate_repo':'publisher/model-Base-GGUF','upstream_repo_revision':'1'*40}
        self.inv={'source_model':M,'source_revision':source['revision'],
          'bf16_sha256':source['bf16_sha256'],'baseline_sha256':H,
          'tensor_inventory':[{'name':'blk.9.ffn_up_exps.weight','shape':[256,256,2],
            'baseline_type':'Q4_K','baseline_payload_bytes':73728}],
          'coverage':[{'expert_tensor':True,'tensor':'blk.9.ffn_up_exps.weight',
                       'zero_experts':[1],'expert_count':2}], 'missing_expert_imatrix':[]}
    def test_published_candidate_is_not_automatically_qualified(self):
        r=q.published_catalog(self.prov,self.inv)
        self.assertIn('UNMEASURED',r['candidate']['qualification'])
        self.assertIsNone(r['comparison']['valid_positions_per_sec'])
    def test_custom_synthesis_removed(self):
        self.assertFalse(hasattr(q,'proposal'))
        self.assertFalse(hasattr(q,'emit_plan'))
        self.assertFalse(hasattr(q,'policy_text'))
    def test_source_must_be_base(self):
        self.prov['source_model']=M.replace('-Base','')
        with self.assertRaises(ValueError):q.published_catalog(self.prov,self.inv)
    def test_immutable_publisher_revision_required(self):
        self.prov['upstream_repo_revision']='main'
        with self.assertRaises(ValueError):q.published_catalog(self.prov,self.inv)
    def test_published_model_hash_must_match_inventory(self):
        self.prov['local_candidate']['sha256']='b'*64
        with self.assertRaises(ValueError):q.published_catalog(self.prov,self.inv)
    def test_unseen_expert_is_unknown_not_low_importance(self):
        r=q.published_catalog(self.prov,self.inv)
        self.assertEqual(r['candidate']['calibration_limitations'][0]['interpretation'],
                         'UNKNOWN_SENSITIVITY_NOT_LOW_IMPORTANCE')
    def test_no_custom_quant_allowed(self):
        r=q.published_catalog(self.prov,self.inv)
        self.assertFalse(r['custom_quantization_allowed'])
        self.assertFalse(r['weight_rewriting_allowed'])
    def test_coverage_normalization(self):
        r=q.coverage_entry('blk.9.ffn_up_exps.weight',[2,0],[4,8,0,0],[2,4,2])
        self.assertEqual(r['experts'][0]['mean_input_squared_when_seen'],3)
        self.assertIsNone(r['experts'][1]['mean_input_squared_when_seen'])
    def test_inconsistent_stats_rejected(self):
        with self.assertRaises(ValueError):q.coverage_entry('x',[0],[1,2],[2,4])
    def test_quant_block_accounting(self):
        self.assertEqual(q.tensor_bytes([256,2],'Q4_K'),288)
        with self.assertRaises(ValueError):q.tensor_bytes([257,2],'Q4_K')
    def test_comparison_rejects_custom_before_measuring(self):
        r={k:H for k in q.RUN_MATCH_FIELDS}
        r.update(source_model=M,source_revision=q.SOURCES[M]['revision'],
          reference_model_sha256=q.SOURCES[M]['bf16_sha256'],
          precision_domain='native_teacher_full_distribution',artifact_origin='local_custom')
        with self.assertRaisesRegex(ValueError,'professional published'):
            q.compare_runs([r,copy.deepcopy(r)])

if __name__=='__main__':unittest.main()
