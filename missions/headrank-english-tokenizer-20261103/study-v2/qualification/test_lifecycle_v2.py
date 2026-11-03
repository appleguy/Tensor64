#!/usr/bin/env python3
"""Regression tests for real lease failure boundaries; no GPU or lease access."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock
import lifecycle_v2 as lc
from post_exit_release_v2 import worker_has_exited


class LifecycleTests(unittest.TestCase):
    def exercise(self, *, failed=False, cleanup=None, release=None):
        receipt = {}
        cleanup = cleanup or Mock(return_value={'synchronized': True, 'allocated_bytes': 0})
        release = release or Mock(return_value={'canonical_lease_released': True})
        writer = Mock()
        done = lc.finalize_owned_lease(receipt, primary_failed=failed,
            cleanup=cleanup, release=release, write_receipt=writer)
        writer.assert_called_once_with(receipt)
        return done, receipt, release

    def test_cleanup_exception_keeps_lease_and_writes_receipt(self):
        done, receipt, release = self.exercise(cleanup=Mock(side_effect=RuntimeError('sync failed')))
        self.assertFalse(done)
        release.assert_not_called()
        self.assertEqual(receipt['cuda_cleanup_error']['message'], 'sync failed')

    def test_traceback_failure_keeps_lease_even_if_allocator_reports_zero(self):
        done, receipt, release = self.exercise(failed=True)
        self.assertFalse(done)
        release.assert_not_called()
        self.assertTrue(receipt['lease_release_pending_post_exit'])

    def test_remaining_allocation_keeps_lease(self):
        done, _, release = self.exercise(cleanup=Mock(return_value={
            'synchronized': True, 'allocated_bytes': 1024}))
        self.assertFalse(done)
        release.assert_not_called()

    def test_unsynchronized_cleanup_keeps_lease(self):
        done, _, release = self.exercise(cleanup=Mock(return_value={
            'synchronized': False, 'allocated_bytes': 0}))
        self.assertFalse(done)
        release.assert_not_called()

    def test_healthy_success_releases_and_verifies(self):
        done, receipt, release = self.exercise()
        self.assertTrue(done)
        release.assert_called_once_with()
        self.assertTrue(receipt['canonical_lease_released'])

    def test_cas_error_preserves_recovery_record(self):
        done, receipt, release = self.exercise(release=Mock(side_effect=RuntimeError('holder changed')))
        self.assertFalse(done)
        release.assert_called_once_with()
        self.assertEqual(receipt['lease_release_error']['message'], 'holder changed')

    def test_unverified_release_is_not_claimed(self):
        done, receipt, _ = self.exercise(release=Mock(return_value={'canonical_lease_released': False}))
        self.assertFalse(done)
        self.assertIn('lease_release_error', receipt)

    def test_source_attestation_binds_actual_loaded_copy(self):
        with tempfile.TemporaryDirectory() as d:
            loaded = Path(d) / 'loaded.py'
            loaded.write_bytes(b'pass\n')
            digest = hashlib.sha256(loaded.read_bytes()).hexdigest()
            pins = {'files': {'expected.py': digest}}
            self.assertTrue(lc.attest_loaded_source(pins, {'expected.py': loaded})[
                'expected.py']['matches_source_pin'])
            loaded.write_bytes(b'raise RuntimeError()\n')
            with self.assertRaisesRegex(RuntimeError, 'Executing source differs'):
                lc.attest_loaded_source(pins, {'expected.py': loaded})

    def test_missing_executing_source_pin_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            loaded = Path(d) / 'loaded.py'
            loaded.write_bytes(b'pass\n')
            with self.assertRaises(RuntimeError):
                lc.attest_loaded_source({'files': {}}, {'loaded.py': loaded})

    @unittest.skipUnless(os.name == 'nt', 'Native Windows identity probe')
    def test_actual_current_process_is_live(self):
        self.assertFalse(worker_has_exited(os.getpid()))

    @unittest.skipUnless(os.name == 'nt', 'Native Windows identity probe')
    def test_actual_terminated_child_is_exited(self):
        child = subprocess.Popen([sys.executable, '-c', 'pass'])
        self.assertEqual(child.wait(timeout=10), 0)
        self.assertTrue(worker_has_exited(child.pid))


if __name__ == '__main__':
    unittest.main(verbosity=2)
