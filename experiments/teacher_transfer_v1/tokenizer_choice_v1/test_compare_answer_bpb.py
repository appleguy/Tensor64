import copy
import unittest

from experiments.teacher_transfer_v1.tokenizer_choice_v1.compare_answer_bpb import compare


class CompareAnswerBPBTest(unittest.TestCase):
 def setUp(self):
  self.docs = []
  for i in range(4):
   self.docs.append({'diagnostic_partial': False, 'panel_sha256': 'a'*64,
                     'checkpoint_sha256': str(i)*64,
                     'tokenizer_sha256': ('b' if i < 2 else 'c')*64,
                     'rows': 2, 'per_prompt': [
                      {'index': 0, 'bytes': 5, 'nll_nats': 2.0+i, 'prompt_clipped': False},
                      {'index': 1, 'bytes': 5, 'nll_nats': 3.0+i, 'prompt_clipped': False}]})

 def test_valid(self):
  out = compare(self.docs, replicates=10)
  self.assertGreater(out['seed_1996_12k_minus_16k_bpb'], 0)
  self.assertEqual(out['replicates'], 10)

 def test_reports_context_clipping_by_paired_seed(self):
  self.docs[2]['per_prompt'][0]['prompt_clipped'] = True
  self.docs[1]['per_prompt'][1]['prompt_clipped'] = True
  self.docs[3]['per_prompt'][1]['prompt_clipped'] = True
  clipping = compare(self.docs, replicates=10)['prompt_clipping']
  self.assertEqual(clipping['counts_by_input'], [0, 1, 1, 1])
  self.assertEqual(clipping['paired_seed_mismatch_counts'], [1, 0])

 def test_rejects_drift(self):
  for case in ('reordered_equal_length', 'duplicate_index', 'mismatched_tokenizer',
               'duplicate_checkpoint', 'nonfinite_nll', 'partial', 'missing_clipping', 'incorrect_count'):
   d = copy.deepcopy(self.docs)
   if case == 'reordered_equal_length': d[2]['per_prompt'].reverse()
   elif case == 'duplicate_index': d[2]['per_prompt'][1]['index'] = 0
   elif case == 'mismatched_tokenizer': d[1]['tokenizer_sha256'] = 'e'*64
   elif case == 'duplicate_checkpoint': d[2]['checkpoint_sha256'] = d[0]['checkpoint_sha256']
   elif case == 'nonfinite_nll': d[2]['per_prompt'][0]['nll_nats'] = float('nan')
   elif case == 'partial': d[0]['diagnostic_partial'] = True
   elif case == 'missing_clipping': del d[0]['per_prompt'][0]['prompt_clipped']
   else: d[0]['rows'] = 3
   with self.subTest(case=case), self.assertRaises(ValueError): compare(d, replicates=10)


if __name__ == '__main__': unittest.main()
