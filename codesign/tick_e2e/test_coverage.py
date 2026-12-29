import unittest
import json
from unittest.mock import patch
from io import StringIO
from .coverage import summarize, main, transfer_coverage
from .g3_recipe import compile_g3_reference


class CoverageTest(unittest.TestCase):
    def test_decisions_share_bytes_but_repeat_reads_cost_again(self):
        demand = [((1, "A"), 64), ((2, "A"), 64), ((2, "B"), 128)]
        choices = {"timed": [(1, "A"), (2, "A")], "placed": [(2, "A")]}
        r = transfer_coverage(demand, choices)
        self.assertEqual(r["covered"], {"calls": 2, "bytes": 128})
        self.assertEqual(r["remaining"], {"calls": 1, "bytes": 128})
        self.assertEqual(r["groups"]["placed"]["bytes"], 64)
        for bad in ([(1, "B")], [(1, "A"), (1, "A")]):
            with self.assertRaises(ValueError):
                transfer_coverage(demand, {"placed": bad})
        with self.assertRaises(ValueError):
            transfer_coverage(demand * 2, {})

    def test_complete_count_and_opaque_omissions(self):
        graph = compile_g3_reference()
        report = summarize(graph)
        self.assertEqual(sum(report['operations'].values()), len(graph.events))
        self.assertEqual(report['operations']['pi_weight'], 20)
        self.assertEqual(report['opaque_events'], sum('opaque' in e.operation for e in graph.events))
        self.assertGreater(report['opaque_events'], 0)
        self.assertFalse(report['complete'])
        self.assertTrue(report['omissions'])
        self.assertEqual(report['service_events'], sum(report['service_bindings'].values()))
        self.assertEqual(report['leases'], sum(report['lease_regions'].values()))

    def test_source_head_setup_scenario(self):
        out = StringIO()
        with patch('sys.argv', ['coverage', '--resident-assets', '--engram-setup', '0x1100fff0', '--norms-setup', '0x1400fff0', '--head-setup', '0x1000fff0', '--router-setup', '0x1200fff0']), \
             patch('sys.stdout', out):
            main()
        report = json.loads(out.getvalue())
        self.assertGreater(report['operations']['head_setup_pi_chunk'], 1)
        self.assertGreater(report['operations']['engram_setup_pi_chunk'], 1)
        self.assertEqual(2, report['operations']['norm_setup_pi_chunk'])
        self.assertEqual(1, report['operations']['norms_native_conversion'])
        self.assertGreater(report['operations']['router_setup_pi_chunk'], 1)
        self.assertEqual(1, report['operations']['router_native'])
        self.assertEqual(1, report['lease_regions']['resident.head_a'])
        self.assertFalse(report['complete'])

    def test_overlapping_dfs_images_rejected(self):
        with patch('sys.argv', ['coverage', '--resident-assets', '--input-row', '0x10000000', '0',
                                '--head-setup', '0x10000000']), patch('sys.stderr', StringIO()):
            with self.assertRaises(SystemExit):
                main()

    def test_polled_idle_handoff_scenario(self):
        out = StringIO()
        with patch('sys.argv', ['coverage', '--input-row', '0x1000fff0', '0',
                                '--input-handoff', 'polled_idle', '--sd-job']), \
             patch('sys.stdout', out):
            main()
        report = json.loads(out.getvalue())
        self.assertEqual(1, report['operations']['input_polled_idle_check'])
        self.assertNotIn('chain_quiesce', report['operations'])
        with patch('sys.argv', ['coverage', '--input-handoff', 'polled_idle']), patch('sys.stderr', StringIO()):
            with self.assertRaises(SystemExit):
                main()

    def test_priority_hit_scenario(self):
        out = StringIO()
        with patch('sys.argv', ['coverage', '--input-cache-hit', '--input-priority', '--sd-job']), \
             patch('sys.stdout', out):
            main()
        report = json.loads(out.getvalue())
        self.assertEqual(1, report['operations']['input_priority_release'])
        self.assertEqual(8, report['operations']['sd_sector_read_opaque'])
        with patch('sys.argv', ['coverage', '--input-priority']), patch('sys.stderr', StringIO()):
            with self.assertRaises(SystemExit):
                main()

    def test_resident_staging_scenario(self):
        out = StringIO()
        contract = json.dumps(dict(asset='head_a', size=33024, source='scenario'))
        with patch('sys.argv', ['coverage', '--resident-assets', '--resident-stage', contract]), \
             patch('sys.stdout', out):
            main()
        report = json.loads(out.getvalue())
        self.assertEqual(1, report['operations']['cart_stage_pi'])
        self.assertEqual(1, report['lease_regions']['resident.head_a'])
        self.assertFalse(report['complete'])

    def test_explicit_scenarios_report_all_classes(self):
        cart = json.dumps(dict(name='head', consumers=['token.rank_b.execute'],
                               release='token.rank_b.execute', size=1056768,
                               source='benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_setup'))
        out = StringIO()
        with patch('sys.argv', ['coverage', '--sd-job', '--input-row', '0x1000fff0', '0', '--cart-stage', cart]), \
             patch('sys.stdout', out):
            main()
        report = json.loads(out.getvalue())
        self.assertEqual(8, report['operations']['sd_sector_read_opaque'])
        self.assertEqual(2, report['operations']['input_pi_chunk'])
        self.assertEqual(1, report['operations']['cart_stage_pi'])
        self.assertEqual(1, report['lease_regions']['cart_stage.head'])
        self.assertFalse(report['complete'])

if __name__ == '__main__':
    unittest.main()
