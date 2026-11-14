import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import recover_wsl_pair as recovery


class Recovery(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(attempt='t19wsl03', pid=665, pgid=664, start='5453',
                                    deadline=10000., owner_sha='a' * 64)
        self.receipt = {'pid': 665, 'pgid': 664, 'starttime_ticks': '5453',
                        'deadline_epoch': 10000., 'owner_sha256': 'a' * 64}
        self.snapshot = {'owners': {'sqqwen': self.receipt},
                         'process': dict(self.receipt, state='S'), 'events': []}

    def test_exact_owner_and_terminal(self):
        self.assertTrue(recovery.validate_snapshot(self.snapshot, self.args))
        self.snapshot['process'] = None
        self.assertFalse(recovery.validate_snapshot(self.snapshot, self.args))

    def test_pid_reuse_rejected(self):
        self.snapshot['process']['starttime_ticks'] = 'different'
        with self.assertRaisesRegex(ValueError, 'PID reused'):
            recovery.validate_snapshot(self.snapshot, self.args)

    def test_changed_receipt_rejected(self):
        self.receipt['owner_sha256'] = 'b' * 64
        with self.assertRaisesRegex(ValueError, 'source/deadline'):
            recovery.validate_snapshot(self.snapshot, self.args)

    def test_wrong_attempt_event_rejected(self):
        self.snapshot['events'] = [{'attempt': 'someother', 'arm': 'sqqwen', 'event': 'END SUCCESS'}]
        with self.assertRaisesRegex(ValueError, 'outbox'):
            recovery.validate_snapshot(self.snapshot, self.args)

    def test_deadline_helper_only_requests_cancel(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = root / 'attempts' / self.args.attempt
            attempt.mkdir(parents=True)
            with patch.object(recovery, 'BASE', root), patch.object(
                    recovery, 'proc_identity', return_value=dict(self.receipt, state='S')):
                recovery.guard(self.args)
            self.assertTrue((attempt / 'CANCEL').exists())
            import json
            record = json.loads((attempt / 'recovery-deadline.json').read_text())
            self.assertFalse(record['quiescence_proven'])

    def test_deadline_helper_does_not_cancel_reused_pid(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = root / 'attempts' / self.args.attempt
            attempt.mkdir(parents=True)
            with patch.object(recovery, 'BASE', root), patch.object(
                    recovery, 'proc_identity', return_value=dict(self.receipt, state='S', starttime_ticks='reused')):
                recovery.guard(self.args)
            self.assertFalse((attempt / 'CANCEL').exists())

    def test_hash_and_containment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / 'result').write_bytes(b'copied')
            report = {'result': hashlib.sha256(b'copied').hexdigest()}
            self.assertEqual(recovery.verify_files(root, report), 1)
            (root / 'result').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                recovery.verify_files(root, report)
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                recovery.verify_files(root, {'../result': 'a' * 64})
            (root / 'link').symlink_to(root / 'result')
            with self.assertRaisesRegex(ValueError, 'path mismatch'):
                recovery.verify_files(root, {'link': hashlib.sha256(b'corrupt').hexdigest()})


if __name__ == '__main__':
    unittest.main()
