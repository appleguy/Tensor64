"""ICLR 2026 exact-subset assumption checks: CPU-only toy oracle."""
import unittest
from experiments.teacher_transfer_v1.sco301_subset_bpe_gate_v1 import (
    bpe_structural_gate, toy_cover_oracle,
)
class OrderedSubsetGates(unittest.TestCase):
    @staticmethod
    def fixture(merges,ignore=False):
        return {"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2,"aba":3},
             "merges":merges,"ignore_merges":ignore},
             "added_tokens":[{"id":100,"content":"<EOS>"}],
             "pre_tokenizer":{"type":"ByteLevel"},"normalizer":None}
    def test_ordered_merge_prefix_permits_only_the_syntactic_claim(self):
        source=self.fixture([["a","b"],["ab","a"]])
        target=self.fixture([["a","b"]])
        target["model"]["vocab"].pop("aba")
        result=bpe_structural_gate(source,target)
        self.assertTrue(result["target_merges_exact_source_prefix"])
        self.assertTrue(result["simple_exact_fast_path_eligible"])
        self.assertEqual(result["target_merges_skipped_before_last_retained"],0)
    def test_arbitrary_text_subset_is_not_ordered_prefix(self):
        source=self.fixture([["a","b"],["ab","a"]])
        target=self.fixture([["ab","a"]])
        target["model"]["vocab"].pop("ab")
        result=bpe_structural_gate(source,target)
        self.assertTrue(result["reduced_token_strings_are_original_subset"])
        self.assertFalse(result["target_merges_exact_source_prefix"])
        self.assertFalse(result["simple_exact_fast_path_eligible"])
    def test_ignore_merges_defeats_simple_gate(self):
        source=self.fixture([["a","b"]],True)
        target=self.fixture([["a","b"]],True)
        result=bpe_structural_gate(source,target)
        self.assertTrue(result["target_merges_exact_source_prefix"])
        self.assertFalse(result["simple_exact_fast_path_eligible"])
    def test_added_token_spellings_must_match(self):
        source=self.fixture([["a","b"]])
        target=self.fixture([["a","b"]])
        target["added_tokens"][0]["content"]="<ROLE>"
        self.assertFalse(bpe_structural_gate(source,target)["simple_exact_fast_path_eligible"])
    def test_merges_same_text_different_order_refused(self):
        source=self.fixture([["a","b"],["ab","a"]])
        target=self.fixture([["ab","a"],["a","b"]])
        result=bpe_structural_gate(source,target)
        self.assertFalse(result["target_merges_source_order_preserved"])
        self.assertFalse(result["simple_exact_fast_path_eligible"])
    def test_toy_canonical_cover_marginal(self):
        x=toy_cover_oracle()
        self.assertAlmostEqual(x["source_first_token_a"],0.2)
        self.assertAlmostEqual(x["target_first_byte_a"],0.9)
        self.assertAlmostEqual(x["next_target_b_given_a"],7/9)
        self.assertTrue(x["naive_source_softmax_mapping_is_wrong"])
if __name__=="__main__":unittest.main()
