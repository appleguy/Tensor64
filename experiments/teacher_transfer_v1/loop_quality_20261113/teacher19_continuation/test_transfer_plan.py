import hashlib
import importlib.util
from pathlib import Path
import unittest

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location('transfer_plan', here / 'transfer_plan.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
manifest = (here.parent / 'teacher19_v2/teacher19_v2.manifest').read_bytes()

class TransferPlanTest(unittest.TestCase):
    def test_original_pinned_inventory_and_original_start_final_separation(self):
        entries = p.inventory(manifest)
        self.assertEqual(len(entries), 101)
        for arm in p.FINALS:
            entries_for_arm = [x for x in entries if x['kind'] in ('final-checkpoint', 'original-start') and '/out-' + arm + '19/' in x['source']]
            self.assertEqual({x['sha256'] for x in entries_for_arm}, {p.FINALS[arm], p.STARTS[arm]})
        self.assertEqual(len({x['destination'].casefold() for x in entries}), len(entries))
        self.assertEqual(sum(x['kind'] == 'observed-original-snapshot' for x in entries), 12)
        self.assertTrue(any(x['source'].endswith('receipt.log') for x in entries))

    def test_pin_and_unsafe_mapping_fail_closed(self):
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            p.inventory(manifest + b' ')
        for source in (p.T + '../escape', p.T + 'a//b', p.T + 'a/./b', p.T + 'a\\b', '/other/file'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                p.map_path(source)

    def test_collision_and_missing_manifest_entry_fail(self):
        lines = manifest.splitlines(keepends=True)
        duplicate = b''.join(lines[:-1] + [lines[0]])
        for data in (duplicate, b''.join(lines[:-1])):
            with self.assertRaises(ValueError):
                p.inventory(data, hashlib.sha256(data).hexdigest())

if __name__ == '__main__':
    unittest.main()
