import unittest
from experiments.g2b_sft_design.filter_e3_sft import partition


class FakeIndex:
    def scan(self, text):
        return [{'unit': 0, 'methods': ['exact_13gram']}] if 'match' in text else []


class FilterTest(unittest.TestCase):
    def test_scans_every_turn_and_removes_old_pair_metadata(self):
        records = [{'record_id': 'safe', 'turns': [['user', 'q'], ['assistant', 'a']],
                    'source_id': 's', 'kind': 'chat', 'pair_id': 'old', 'voice': 'neutral'},
                   {'record_id': 'bad', 'turns': [['user', 'q'], ['assistant', 'match']], 'source_id': 's'}]
        units = [{'set': 'answer391', 'item': '0', 'field': 'answer'}]
        kept, dropped = partition(records, FakeIndex(), units)
        self.assertEqual([r['record_id'] for r in kept], ['safe'])
        self.assertNotIn('pair_id', kept[0])
        self.assertEqual(dropped[0]['hits'][0]['field'], 'answer')
        kept, dropped = partition(records[:1], FakeIndex(), units, {'q': [0]})
        self.assertEqual(len(kept), 0)
        self.assertEqual(dropped[0]['hits'][0]['methods'], ['exact_normalized_text'])


if __name__ == '__main__':
    unittest.main()
