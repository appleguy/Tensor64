"""Reject matching-input cache results from another numerical contract."""
import copy,unittest
from scripts.build_sol5_pipeline_v1 import validate_oracle_cache
class OracleCache(unittest.TestCase):
    def setUp(self):
        self.request={'blob_sha256':'a'*64,'source_commit':'b'*40,'oracle':'unmodified_committed_SOL4_C_CPU_backend','norm_contract':'SOL4_FP32','softmax_contract':'SOL4_FP32'}
        self.cache={**self.request,'results':[{'ids':[1,2],'tokens':[3],'logit_crc32':['12345678']}]}
    def test_accepts_same_contract(self):validate_oracle_cache(self.cache,self.request,[[1,2]])
    def test_accepts_legacy_baseline_fields(self):
        self.cache.pop('norm_contract');self.cache.pop('softmax_contract');validate_oracle_cache(self.cache,self.request,[[1,2]])
    def test_rejects_fixed_softmax_disguised_as_baseline(self):
        self.cache['oracle']='SOL5_fixed_softmax_contract_CPU_with_local_relative_L1_gate_0.006'
        with self.assertRaises(ValueError):validate_oracle_cache(self.cache,self.request,[[1,2]])
    def test_rejects_precision_mismatch_even_if_oracle_label_matches(self):
        self.cache['norm_contract']='q14_bfp_v1'
        with self.assertRaises(ValueError):validate_oracle_cache(self.cache,self.request,[[1,2]])
    def test_rejects_wrong_ids(self):
        with self.assertRaises(ValueError):validate_oracle_cache(self.cache,self.request,[[1,4]])
    def test_rejects_quant_precision_mismatch(self):
        self.cache['quant_contract']='q24_standalone_v1'
        with self.assertRaises(ValueError):validate_oracle_cache(self.cache,self.request,[[1,2]])
    def test_rejects_wrong_output_shape(self):
        self.cache['results'][0]['tokens']=[]
        with self.assertRaises(ValueError):validate_oracle_cache(self.cache,self.request,[[1,2]])
if __name__=='__main__':unittest.main()
