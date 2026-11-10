import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from experiments.g2b_sft_design.assemble_decay_branch import selected
from experiments.g2b_sft_design.chat_leakage_receipt import screen_status
from experiments.g2b_sft_design.source_manifest import read_manifest


def write(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True) + '\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AssemblyTests(unittest.TestCase):
    def test_empty_skip_is_explicit_and_not_a_dropped_input(self):
        empty = {'phase': 'sft', 'empty_sft': True, 'sources': []}
        self.assertEqual(screen_status(empty, [], []), ('PASS', True))
        self.assertEqual(screen_status(empty, [{}], []), ('FAIL', False))
        self.assertEqual(screen_status({'phase': 'decay', 'sources': []}, [], []), ('FAIL', False))
        self.assertEqual(screen_status({'phase': 'sft', 'sources': []}, [{}], []), ('FAIL', False))
        self.assertEqual(screen_status({}, [{}], [{'accepted_for_training': False}]), ('FAIL', False))

    def test_manifest_and_source_receipts_must_bind_exact_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            row = {'record_id': 'r', 'candidate_sha256': 'a' * 64, 'role': 'TRAIN', 'source_family': 'f',
                   'accepted_for_training': True, 'turns': [['user', 'q'], ['assistant', 'a']]}
            src = p / 'rows.jsonl'; srcsha = write(src, row)
            manifest = p / 'manifest.json'
            sha = write(manifest, {'version': 1, 'role': 'TRAIN', 'phase': 'sft', 'train_source_families': ['f'],
                                   'sources': [{'source_id': 's', 'kind': 'chat', 'path': src.name, 'sha256': srcsha}]})
            for name in ('rights', 'leakage'):
                receipt = {'schema': 't64-g2b-chat-' + name + '-v1', 'status': 'PASS', 'role': 'TRAIN', 'manifest_sha256': sha}
                if name == 'leakage': receipt['checks'] = ['13gram', 'minhash', 'dev', 'eval', 'panels', 'references']
                write(p / (name + '-receipt.json'), receipt)
            kept = p / 'kept.tsv'; kept.write_text('root\tu\tneutral\tr\t' + 'a' * 64 + '\n')
            rows, n, _ = selected(kept, [manifest])
            self.assertEqual((len(rows), n), (1, 1))
            (p / 'rights-receipt.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'invalid source rights'):
                selected(kept, [manifest])

    def test_empty_manifest_restricted_to_explicit_sft(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'empty.json'
            payload = {'version': 1, 'role': 'TRAIN', 'phase': 'sft', 'empty_sft': True,
                       'train_source_families': ['f'], 'sources': []}
            digest = write(p, payload)
            self.assertEqual(read_manifest(p, digest, 'TRAIN', allow_empty_sft=True)['records'], [])
            payload['phase'] = 'decay'; digest = write(p, payload)
            with self.assertRaises(ValueError): read_manifest(p, digest, 'TRAIN', allow_empty_sft=True)


if __name__ == '__main__':
    unittest.main()
