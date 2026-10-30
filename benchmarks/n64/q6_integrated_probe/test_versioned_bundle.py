"""No-hardware path validation for immutable Q6 private build versions."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_rdram_probe_physical as runner

class VersionedBundleTests(unittest.TestCase):
    def test_legacy_and_named_child_preserve_original(self):
        with tempfile.TemporaryDirectory() as t:
            root = (Path(t) / 'q6').resolve()
            root.mkdir()
            original = root / 'build_receipt.json'
            original.write_text('old unchanged bytes')
            before = original.read_bytes()
            with patch.object(runner, 'Q6_DECODED_REUSE_BUILD_DIR', root):
                self.assertEqual(runner.q6_decoded_reuse_bundle_dir(original), root)
                self.assertEqual(runner.q6_decoded_reuse_bundle_dir(root/'build-20261029-v2'/'build_receipt.json'), root/'build-20261029-v2')
                for bad in [root/'other'/'build_receipt.json', root/'build-v2'/'wrong.json', root.parent/'outside'/'build_receipt.json', root/'build-v2'/'nested'/'build_receipt.json']:
                    with self.assertRaises(runner.StockPreflightError):
                        runner.q6_decoded_reuse_bundle_dir(bad)
            self.assertEqual(original.read_bytes(), before)

    def test_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / 'q6'; root.mkdir()
            outside = Path(t)/'outside'; outside.mkdir()
            (root/'build-escape').symlink_to(outside, target_is_directory=True)
            with patch.object(runner, 'Q6_DECODED_REUSE_BUILD_DIR', root):
                with self.assertRaises(runner.StockPreflightError):
                    runner.q6_decoded_reuse_bundle_dir(root/'build-escape'/'build_receipt.json')

if __name__ == '__main__':
    unittest.main()
