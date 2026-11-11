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

    def test_typed_float_arithmetic_without_float_tokens(self):
        from codesign.numerics_v1.typed_inventory import scan
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            root = Path(d)
            path = root / 'benchmarks/n64/float.c'
            path.parent.mkdir(parents=True)
            path.write_text('float f(float x, float y) { return x + y; }\n')
            first = scan(root, path.relative_to(root))
            self.assertTrue(any(r['operation'] == '+' and r['result_type'] == 'float' for r in first))
            path.write_text('float f(float x, float y) { return x - y; }\n')
            second = scan(root, path.relative_to(root))
            self.assertTrue(any(r['operation'] == '-' for r in second))
            self.assertNotEqual(first, second)

    def test_host_scan_reports_uncompilable_units(self):
        from codesign.numerics_v1.typed_inventory import scan_all_with_failures, UNIT
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            root = Path(d)
            (root / UNIT).parent.mkdir(parents=True)
            (root / UNIT).write_text('float f(float x) { return x + 1; }\n')
            runtime = root / inv.RUNTIME
            runtime.mkdir(parents=True)
            (runtime / 'bad.h').write_text('#include "missing.h"\n')
            (runtime / 'new.c').write_text('double f(double x) { return x * 2; }\n')
            rows, failures = scan_all_with_failures(root)
            self.assertTrue(any(r['translation_unit'].endswith('new.c') and r['operation'] == '*' for r in rows))
            self.assertEqual([Path(f['translation_unit']).name for f in failures], ['bad.h'])

    def test_rsp_static_inventory(self):
        from codesign.numerics_v1.rsp_inventory import scan
        rows = scan(inv.ROOT)
        self.assertTrue(any(r['opcode'] == 'vsar' and r['unit'] == 'RSP VU' for r in rows))
        self.assertTrue(any(r['opcode'] == 'lqv' and r['class'] == 'vector memory' for r in rows))
        self.assertTrue(all(r['count_per_token'] is None for r in rows))

    def test_physical_stage_is_not_service_price(self):
        stages = inv.physical_profile()
        softmax = next(x for x in stages if x['stage'] == 'softmax/weight')
        self.assertEqual(softmax['value'], 126.750)
        self.assertIn('inclusive', softmax['evidence_class'])
        self.assertIn('synthetic', softmax['scope'])

    def test_tick_counts_and_pricing(self):
        tick = inv.generate()['tick_graph']
        self.assertEqual(sum(g['count_per_token'] for g in tick['groups']), tick['total_events'])
        self.assertEqual(sum(g['priced_event_count'] for g in tick['groups']), tick['priced_events'])
        self.assertFalse(tick['graph_complete'])
        doc = inv.generate()
        self.assertEqual(sum(e['count_per_token'] for e in doc['tick_unpriced_events']),
                         sum(e['unpriced_event_count'] for e in tick['groups']))
        sampler = next(g for g in tick['groups'] if g['operation'] == 'sampler')
        self.assertEqual(sampler['count_per_token'], 1)
        self.assertEqual(sampler['priced_event_count'], 1)
        self.assertEqual(sampler['unit'], 'VR4300 integer')

    def test_new_sightings_and_comment_mask(self):
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            root = Path(d)
            src = root / inv.RUNTIME
            src.mkdir(parents=True)
            (src / 'new.c').write_text('/* float 1.0f */\nfloat x = sqrtf(1.0f);\nint y=(int)x;\nfloat z=(float)1;\n')
            rows = inv.scan(root)
            self.assertEqual([row['line'] for row in rows], [2, 3, 4])
            self.assertIn('libm_call', rows[0]['classes'])
            self.assertIn('cast_candidate', rows[1]['classes'])
            self.assertEqual(rows[2]['classes'], ['cast_candidate', 'float_sighting'])
