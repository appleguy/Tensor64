import json
import tempfile
import unittest
from pathlib import Path
from experiments.convention_curriculum_v1.forge import seal
from experiments.g2b_sft_design.build_filter_v3_sft import pair, resolve


class FilterV3Test(unittest.TestCase):
    def test_resolves_exact_review_and_rejects_modified_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'shard1-w1' / 'run'
            d = root / 'units' / 'g1-1' / 'neutral'
            d.mkdir(parents=True)
            candidate = seal({'candidate_id': 'c', 'messages': [{'role': 'user', 'content': 'Q'},
                             {'role': 'assistant', 'content': 'A'}], 'source_ids': ['g1-1']}, 'candidate_sha256')
            obj = seal({'drafts': {'candidates': [candidate], 'packet': {'sources': [
                {'source_id': 'g1-1', 'p2': {'doc_id': 'g1-1', 'source_family': 'f'}}]}},
                'reviews': [{'candidate_id': 'c', 'candidate_sha256': candidate['candidate_sha256'],
                             'verdict': 'accept'}]}, 'review_bundle_sha256')
            path = d / 'qa-critic-reviewed.json'
            path.write_text(json.dumps(obj))
            kept = Path(tmp) / 'kept.tsv'
            kept.write_text(f"{root}\tg1-1\tneutral\tc\t{candidate['candidate_sha256']}\n")
            self.assertEqual(resolve(kept)[0]['turns'], [['user', 'Q'], ['assistant', 'A']])
            obj['drafts']['candidates'][0]['messages'][1]['content'] = 'tampered'
            path.write_text(json.dumps(obj))
            with self.assertRaises(ValueError):
                resolve(kept)

    def test_pair_requires_identical_prompt_and_grounding(self):
        def row(rid, voice, question, doc):
            return {'record_id': rid, 'filter_group': 'g', 'filter_voice': voice,
                    'turns': [['user', question], ['assistant', 'answer']],
                    'source_family': 'f', 'p2_doc_ids': [doc]}
        records = [row('a', 'neutral', 'Q', '1'), row('b', 'ultra', 'Q', '1'),
                   row('c', 'ultra', 'different', '1'), row('d', 'neutral', 'Q', '2')]
        result = pair(records)
        self.assertEqual(result['pairs'], 1)
        self.assertEqual(result['unpaired'], {'neutral': 1, 'ultra': 1})
        self.assertEqual(records[0]['pair_id'], records[1]['pair_id'])
        self.assertNotIn('pair_id', records[2])


if __name__ == '__main__':
    unittest.main()
