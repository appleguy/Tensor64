import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evalq_lineage as lineage

REPO = Path(__file__).resolve().parents[3]


class Fixed95Lineage(unittest.TestCase):
    def test_actual_panel_source_join(self):
        payload, receipt = lineage.recover(
            REPO / 'experiments/g2b_evaluation_v1',
            REPO / 'experiments/g2b_sft_design/loop_eval_questions.jsonl')
        rows = [json.loads(line) for line in payload.splitlines()]
        self.assertEqual(len({r['id'] for r in rows}), 95)
        self.assertEqual(receipt['matched_questions'], 95)
        self.assertFalse(receipt['independent_human_verification'])
        self.assertFalse(receipt['quality_scored'])
        self.assertEqual(hashlib.sha256(payload).hexdigest(), receipt['private_references_sha256'])

    def test_modified_loop_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            q = Path(temp) / 'loop.jsonl'
            original = REPO / 'experiments/g2b_sft_design/loop_eval_questions.jsonl'
            q.write_bytes(original.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                lineage.recover(REPO / 'experiments/g2b_evaluation_v1', q)

    def test_ambiguous_source_id_rejected(self):
        original = lineage.read_pinned

        def duplicate_id(path, pin):
            rows = original(path, pin)
            if Path(path).name == 'gate_panel.jsonl':
                rows[1]['id'] = rows[0]['id']
            return rows

        with patch.object(lineage, 'read_pinned', side_effect=duplicate_id):
            with self.assertRaisesRegex(ValueError, 'ambiguous'):
                lineage.recover(REPO / 'experiments/g2b_evaluation_v1',
                                REPO / 'experiments/g2b_sft_design/loop_eval_questions.jsonl')

    def test_reordered_source_rejected(self):
        original = lineage.read_pinned

        def reorder(path, pin):
            rows = original(path, pin)
            if Path(path).name == 'gate_panel.jsonl':
                rows.reverse()
            return rows

        with patch.object(lineage, 'read_pinned', side_effect=reorder):
            with self.assertRaisesRegex(ValueError, 'order'):
                lineage.recover(REPO / 'experiments/g2b_evaluation_v1',
                                REPO / 'experiments/g2b_sft_design/loop_eval_questions.jsonl')


if __name__ == '__main__':
    unittest.main()
