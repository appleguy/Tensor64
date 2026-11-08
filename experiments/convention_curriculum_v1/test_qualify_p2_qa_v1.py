import unittest
from experiments.convention_curriculum_v1.qualify_p2_qa_v1 import select_complete_pairs

class QualificationPairTest(unittest.TestCase):
    def test_keep_only_complete_matched_pairs(self):
        neutral = {'pair_id': 'a', 'voice': 'neutral', 'p2_doc_ids': ['doc']}
        ultra = {'pair_id': 'a', 'voice': 'ultra', 'p2_doc_ids': ['doc']}
        held = {'pair_id': 'b', 'voice': 'neutral', 'p2_doc_ids': ['doc']}
        self.assertEqual(select_complete_pairs([neutral, ultra, held]), [neutral, ultra])
        with self.assertRaises(ValueError):
            select_complete_pairs([neutral, {**ultra, 'p2_doc_ids': ['other']}])

class QualificationBindingTest(unittest.TestCase):
    def test_rejects_changed_compiler_record(self):
        from experiments.convention_curriculum_v1.qualify_p2_qa_v1 import verify_compiled_records
        expected = [{'record_id': 'a', 'accepted_for_training': False, 'call_context': 'no-guidance-reported'}]
        verify_compiled_records([{**expected[0], 'kind': 'chat', 'source_id': 'p'}], expected)
        with self.assertRaises(ValueError):
            verify_compiled_records([{**expected[0], 'call_context': 'changed', 'kind': 'chat', 'source_id': 'p'}], expected)
