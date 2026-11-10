import hashlib
import tempfile
import unittest
from pathlib import Path

from build_fit_manifest import validate_rows


class FitManifestTest(unittest.TestCase):
    def test_utf8_row_and_source_are_verified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'draft.json'
            source.write_text('{"answer":"café"}\n')
            text = 'café'
            row_hash = hashlib.sha256(text.encode()).hexdigest()
            source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            fit = [{'text': text, 'sha256': row_hash}]
            manifest = [{'row_id': '0', 'row_sha256': row_hash, 'source_file': 'draft.json',
                         'source_file_sha256': source_hash, 'byte_count': '5'}]
            validate_rows(fit, manifest, root)
            manifest[0]['source_file_sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
                validate_rows(fit, manifest, root)

    def test_missing_or_misordered_manifest_rows_fail(self):
        fit = [{'text': 'x', 'sha256': hashlib.sha256(b'x').hexdigest()}]
        with self.assertRaisesRegex(ValueError, 'row mismatch'):
            validate_rows(fit, [], Path('.'))
        with self.assertRaisesRegex(ValueError, 'row mapping mismatch'):
            validate_rows(fit, [{'row_id': '1', 'row_sha256': fit[0]['sha256']}], Path('.'))


if __name__ == '__main__':
    unittest.main()
