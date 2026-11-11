import unittest
from answer_bpb import panel_rows, compare


class AnswerBpbTests(unittest.TestCase):
    def test_panel_excludes_training_prompt_duplicates(self):
        kept = [{'candidate_id': str(i), 'candidate_sha256': str(i), 'messages': [{'role':'user','content':str(i)}, {'role':'assistant','content':'answer'}]} for i in range(1590)]
        kept.append({'candidate_id':'duplicate','candidate_sha256':'x','messages':[{'role':'user','content':'0'},{'role':'assistant','content':'held'}]})
        order = [[str(i), str(i), 'ce'] for i in range(1589)]
        self.assertEqual(panel_rows(kept, order), [{'prompt':'1589','answer':'answer'}])

    def test_comparison_paired_and_bound(self):
        def doc(n): return {'diagnostic_partial':False,'panel_sha256':'abc','per_prompt':[{'bytes':2,'nll_nats':n}]}
        docs = [doc(1),doc(2),doc(3),doc(6)]
        result = compare(docs)
        self.assertAlmostEqual(result['mean_c16_minus_p16_bpb'], (result['seed_1996_c16_minus_p16_bpb'] + result['seed_1997_c16_minus_p16_bpb']) / 2)
        docs[3]['panel_sha256']='other'
        with self.assertRaises(ValueError): compare(docs)

if __name__ == '__main__': unittest.main()
