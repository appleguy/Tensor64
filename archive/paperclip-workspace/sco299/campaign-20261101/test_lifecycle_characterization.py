"""Offline characterization only; never contacts Runpod or uses real journals."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/cloud_probe/ops/pod_lifecycle.py')
spec = importlib.util.spec_from_file_location('pod_lifecycle', SOURCE)
lifecycle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lifecycle)


class FakeAPI:
    def __init__(self, response):
        self.response, self.deleted = response, []

    def pods(self):
        return self.response

    def delete(self, pod_id):
        self.deleted.append(pod_id)


class Characterize(unittest.TestCase):
    def journal(self, entries):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'journal.jsonl'
        path.write_text(''.join(json.dumps(x) + '\n' for x in entries))
        return path

    def test_malformed_list_is_incorrectly_treated_as_absent(self):
        self.assertTrue(lifecycle.is_pod_absent(FakeAPI((200, {'unexpected': 'shape'})), 'owned'))

    def test_network_failure_never_proves_absence(self):
        self.assertFalse(lifecycle.is_pod_absent(FakeAPI((0, {'error': 'timeout'})), 'owned'))

    def test_unknown_id_is_not_deleted_on_unavailable_listing(self):
        path = self.journal([{'event': 'intent', 'pod_name': 'campaign-one', 'deadline_ts': 1}])
        api = FakeAPI((0, {'error': 'timeout'}))
        result = lifecycle.reap(api, live=True, journal_path=path, now_ts=2)
        self.assertFalse(result[0]['success'])
        self.assertEqual(api.deleted, [])

    def test_late_id_can_resolve_by_name_but_not_volume(self):
        path = self.journal([{'event': 'intent', 'pod_name': 'campaign-one', 'deadline_ts': 1}])
        api = FakeAPI((200, [{'name': 'campaign-one', 'id': 'owned'}]))
        result = lifecycle.reap(api, live=False, journal_path=path, now_ts=2)
        self.assertEqual(result[0]['pod_id'], 'owned')
        self.assertNotIn('volume_verified_absent', result[0])

    def test_corrupt_entry_is_silently_ignored(self):
        path = self.journal([{'event': 'intent', 'pod_name': 'campaign-one', 'deadline_ts': 1}])
        with path.open('a') as f:
            f.write('{broken\n')
        self.assertIn('campaign-one', lifecycle.read_journal_state(path))

    def test_duplicate_pod_names_choose_last_without_ambiguity_error(self):
        path = self.journal([{'event': 'intent', 'pod_name': 'campaign-one', 'deadline_ts': 1}])
        api = FakeAPI((200, [{'name': 'campaign-one', 'id': 'first'},
                             {'name': 'campaign-one', 'id': 'second'}]))
        result = lifecycle.reap(api, live=False, journal_path=path, now_ts=2)
        self.assertEqual(result[0]['pod_id'], 'second')

    def test_unrelated_pod_is_not_deleted_on_successful_list(self):
        path = self.journal([{'event': 'intent', 'pod_name': 'campaign-one', 'deadline_ts': 1}])
        api = FakeAPI((200, [{'name': 'unrelated', 'id': 'other'}]))
        result = lifecycle.reap(api, live=True, journal_path=path, now_ts=2)
        self.assertFalse(result[0]['success'])
        self.assertEqual(api.deleted, [])


if __name__ == '__main__':
    unittest.main()
