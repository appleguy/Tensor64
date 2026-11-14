import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('preflight', Path(__file__).with_name('receipt_preflight.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class ReceiptPreflightTest(unittest.TestCase):
    def test_pin_failure_precedes_all_commands(self):
        with patch.object(p, 'pinned', side_effect=ValueError('bad pin')), patch.object(p, 'run') as run:
            with self.assertRaises(ValueError):
                p.verify()
            run.assert_not_called()

    def test_manifest_failure_stops_before_receipts(self):
        with patch.object(p, 'pinned'), patch.object(p, 'run', side_effect=RuntimeError('manifest mismatch')) as run:
            with self.assertRaises(RuntimeError):
                p.verify()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[:2], ('sha256sum', '--check'))

    def test_receipt_failure_stops_pair(self):
        with patch.object(p, 'pinned'), patch.object(p, 'run', side_effect=['', '', '', RuntimeError('bad receipt')]) as run:
            with self.assertRaises(RuntimeError):
                p.verify()
            self.assertEqual(run.call_count, 4)
            args = run.call_args.args
            self.assertIn('receipt', args)
            self.assertEqual(args.count('--expect-input'), 4)
            self.assertIn('t19v2.sqqwen.seed19.sqqwen19.gpu0.ztO9ZnoS', args)

    def test_invalid_final_sha_stops(self):
        with patch.object(p, 'pinned'), patch.object(p, 'run', side_effect=['', '', '', 'not-a-sha']):
            with self.assertRaisesRegex(ValueError, 'invalid final SHA'):
                p.verify()


if __name__ == '__main__':
    unittest.main()
