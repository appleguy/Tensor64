import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('numerics_inventory', HERE / 'inventory.py')
inv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inv)


class InventoryTest(unittest.TestCase):
    def test_generated_files_current(self):
        doc = inv.generate()
        self.assertEqual(json.loads((HERE / 'inventory.json').read_text()), doc)
        self.assertEqual((HERE / 'inventory.md').read_text(), inv.markdown(doc))

    def test_tick_counts_and_pricing(self):
        tick = inv.generate()['tick_graph']
        self.assertEqual(sum(g['count_per_token'] for g in tick['groups']), tick['total_events'])
        self.assertEqual(sum(g['priced_event_count'] for g in tick['groups']), tick['priced_events'])
        self.assertFalse(tick['graph_complete'])
        sampler = next(g for g in tick['groups'] if g['operation'] == 'sampler')
        self.assertEqual(sampler['count_per_token'], 1)
        self.assertEqual(sampler['priced_event_count'], 1)
        self.assertEqual(sampler['unit'], 'VR4300 integer')

    def test_new_sightings_and_comment_mask(self):
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            root = Path(d)
            src = root / inv.RUNTIME
            src.mkdir(parents=True)
            (src / 'new.c').write_text('/* float 1.0f */\nfloat x = sqrtf(1.0f);\nint y=(int)x;\n')
            rows = inv.scan(root)
            self.assertEqual([row['line'] for row in rows], [2, 3])
            self.assertIn('libm_call', rows[0]['classes'])
            self.assertIn('cast_candidate', rows[1]['classes'])
