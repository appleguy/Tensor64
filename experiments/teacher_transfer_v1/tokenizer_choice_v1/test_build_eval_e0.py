import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from build_eval_e0 import add_source, export, inventory


class FactoryInventoryTest(unittest.TestCase):
    def test_verified_export_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = 'a source café'.encode()
            store = root / 'store'
            store.write_bytes(b'x' + data)
            digest = hashlib.sha256(data).hexdigest()
            sources = {}
            add_source(sources, 'doc', digest, 1, len(data), 'family')
            add_source(sources, 'doc', digest, 1, len(data), 'family')
            with self.assertRaises(ValueError):
                add_source(sources, 'doc', digest, 0, len(data), 'family')
            out = root / 'out'
            export(sources, store, out)
            self.assertEqual(json.loads(out.read_text())['text'], data.decode())
            with self.assertRaises(FileExistsError):
                export(sources, store, out)
            with self.assertRaises(ValueError):
                export({'bad': ('0' * 64, 1, len(data), 'family')}, store, root / 'bad')

    def test_missing_inventory_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                inventory(Path(tmp))


if __name__ == '__main__':
    unittest.main()
