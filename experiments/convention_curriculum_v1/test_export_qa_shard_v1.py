import unittest
from experiments.convention_curriculum_v1.export_qa_shard_v1 import deduplicate_pairs


def pair(i, a, b):
    return [dict(pair_id=i, voice=v, p2_doc_ids=['doc'], labels=[-100, target, 1], supervised_tokens=2)
            for v, target in [('neutral', a), ('ultra', b)]]


class DedupTest(unittest.TestCase):
    def test_drops_both_sides_when_either_target_duplicates(self):
        kept, dropped = deduplicate_pairs(pair('a', 10, 11) + pair('b', 10, 12) + pair('c', 13, 14))
        self.assertEqual([r['pair_id'] for r in kept], ['a', 'a', 'c', 'c'])
        self.assertEqual(dropped, 1)

    def test_incomplete_or_colliding_pair_rejected(self):
        with self.assertRaises(ValueError):
            deduplicate_pairs(pair('a', 10, 11) + pair('a', 12, 13))
        with self.assertRaises(ValueError):
            deduplicate_pairs(pair('a', 10, 11)[:1])
