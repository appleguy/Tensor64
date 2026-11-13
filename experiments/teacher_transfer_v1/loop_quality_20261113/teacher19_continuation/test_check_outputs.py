import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import check_outputs as c

class OutputsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        export = self.root/'export'; export.mkdir()
        files = {}
        for name in c.EXPORT_FILES:
            content = name.encode(); (export/name).write_bytes(content)
            files[name] = {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
        self.manifest = {'schema':'t64-g3-export-v1','checkpoint_sha256':c.FINALS['sqqwen'],
                         'architecture_sha256':c.ARCH_SHA,'tokenizer_sha256':c.TOKENIZER_SHA,
                         'context':256,'files':files}
        self.write_manifest()
        for name, sampler, n in (('panel-t75','t75',2), ('panel-greedy','greedy',2), ('loop400','greedy',400)):
            p = self.root/name; p.mkdir()
            (p/'summary.json').write_text(json.dumps({'sampler':sampler}))
            (p/'generations.jsonl').write_text('{}\n'*n)

    def write_manifest(self):
        (self.root/'export/manifest.json').write_text(json.dumps(self.manifest))

    def test_complete_result_contains_only_aggregate_file_identities(self):
        result = c.check(self.root, 'sqqwen')
        self.assertFalse(result['authorization'])
        self.assertFalse(result['quality_equivalence'])
        self.assertEqual(len(result['files']), len(c.EXPORT_FILES)+7)

    def test_wrong_arm_broken_export_or_loop_rejects(self):
        with self.assertRaisesRegex(ValueError, 'identity'):
            c.check(self.root, 'sqnemo')
        (self.root/'export/g3_rows.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'file mismatch'):
            c.check(self.root, 'sqqwen')
        (self.root/'export/g3_rows.bin').write_bytes(b'g3_rows.bin')
        (self.root/'loop400/generations.jsonl').write_text('{}\n'*399)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            c.check(self.root, 'sqqwen')

    def test_reject_missing_export_pin_and_symlink(self):
        del self.manifest['files']['g3_rows.bin']; self.write_manifest()
        with self.assertRaisesRegex(ValueError, 'identity'):
            c.check(self.root, 'sqqwen')
        (self.root/'link').symlink_to(self.root/'export/g3_rows.bin')
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            c.check(self.root, 'sqqwen')

if __name__ == '__main__':
    unittest.main()
