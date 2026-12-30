"""Exercise retention selection with existing complete same-link bundles."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import planner_build


class RetentionBundleEntryTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv('T64_Q4_PAIR'), 'optional linked retention fixtures')
    def test_unmocked_cli_on_b10_pair(self):
        root = Path(os.environ['T64_Q4_PAIR']).resolve()
        bundles = [root/'retention-b10-20261230/common'/name/'bundle.json' for name in ('32','48')]
        if any(not p.is_file() for p in bundles):
            self.skipTest('same-link retention bundles unavailable')
        config = json.loads(bundles[0].read_text())
        policy = json.loads((bundles[0].parent/config['inputs']['placement']).read_text())['placement']
        description = json.loads((bundles[0].parent/config['inputs']['model-description']).read_text())
        fan = [[1]*description['top_k']+[0]*(description['experts']-description['top_k'])
               for _ in description['expert_layers']]
        with TemporaryDirectory(dir='/Volumes/sNVM/agent-work') as directory:
            base = Path(directory)
            grant = {k:policy[k] for k in ('windows','exclusions','address_space','publication')}
            (base/'grant.json').write_text(json.dumps(grant))
            spec = dict(schema='tick-retention-bundles-v1', demand_scope='offline-calibration',
                        demand_source='synthetic pre-choice test', bundles=list(map(str,bundles)),
                        grant='grant.json', decisions=10, seconds=1, fanout=fan,
                        positions=[1]*len(fan), setup_basis='per-reserved-slot',
                        service=dict(hz=46875000, sd_Bps=20000000, pi_Bps=50000000,
                                     pages=4, landings=2, use=dict(gate=1000,down=1000,activation=1000)),
                        setup_ticks=dict(partial=0,whole=0))
            (base/'manifest.json').write_text(json.dumps(spec))
            run = subprocess.run([sys.executable, '-B', str(Path(planner_build.__file__)),
                                  '--retention-bundles', str(base/'manifest.json'), '--check'],
                                 check=True, text=True, capture_output=True)
            info = json.loads(run.stdout)['retention_selection']
            self.assertEqual(info['scope'],'offline-calibration')
            self.assertEqual(info['measurement'],'modeled')
            self.assertEqual(info['index'],1)

    @unittest.skipUnless(os.getenv('T64_Q4_PAIR'), 'optional linked retention fixtures')
    def test_selected_bundle_reaches_guest_and_incumbent_on_timeout(self):
        from joint_placement_reader import layout_c
        from joint_placement_v8 import load
        root = Path(os.environ['T64_Q4_PAIR']).resolve()
        bundles = [root/'retention-b10-20261230/common'/name/'bundle.json' for name in ('32','48')]
        if any(not path.is_file() for path in bundles):
            self.skipTest('same-link retention bundles unavailable')
        config = json.loads(bundles[0].read_text())
        policy = json.loads((bundles[0].parent/config['inputs']['placement']).read_text())['placement']
        grant = {k:policy[k] for k in ('windows','exclusions','address_space','publication')}
        description = json.loads((bundles[0].parent/config['inputs']['model-description']).read_text())
        fan = [[1]*description['top_k']+[0]*(description['experts']-description['top_k'])
               for _ in description['expert_layers']]
        spec = dict(schema='tick-retention-bundles-v1', demand_scope='offline-calibration',
                    demand_source='synthetic pre-choice fixture', bundles=list(map(str,bundles)),
                    grant='/fixture-grant.json', decisions=10, seconds=1, fanout=fan,
                    positions=[1]*len(fan), setup_basis='per-reserved-slot',
                    service=dict(hz=46875000, sd_Bps=20000000, pi_Bps=50000000,
                                 pages=4, landings=2, use=dict(gate=1000,down=1000,activation=1000)),
                    setup_ticks=dict(partial=0, whole=0))
        manifest = Path('/fixture-retention.json')
        original = Path.read_text
        def read(path,*args,**kwargs):
            if path == manifest:
                return json.dumps(spec)
            if path == Path('/fixture-grant.json'):
                return json.dumps(grant)
            return original(path,*args,**kwargs)
        with patch.object(Path,'read_text',read):
            for partial, expected in ((1000000000,0),(0,1)):
                spec['setup_ticks'] = dict(partial=partial,whole=0)
                with self.subTest(expected=expected), patch.object(sys,'argv',['planner_build.py',
                        '--retention-bundles',str(manifest),'--output','/Volumes/NVM/T64-build/no-link-test']), \
                        patch('planner_build.subprocess.call',return_value=0) as build, \
                        contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(planner_build.main(),0)
                    summary = json.loads(output.getvalue().splitlines()[0])
                    self.assertEqual(summary['retention_selection']['index'],expected)
                    command = build.call_args.args[0]
                    chosen = json.loads(bundles[expected].read_text())
                    self.assertEqual(Path(command[command.index('--placement')+1]),
                                     (bundles[expected].parent/chosen['inputs']['placement']).resolve())
                    self.assertEqual(command[command.index('--placement-grant')+1], str(Path('/fixture-grant.json')))
                    selected = load(Path(command[command.index('--placement')+1]),
                                    description=description, grant_path=Path('/fixture-grant.json'))
                    peer = load(Path(command[command.index('--placement-peer')+1]),
                                description=description, grant_path=Path('/fixture-grant.json'))
                    c = layout_c(selected, quota_floor=4, peer=peer)
                    self.assertIn('MRP_CAPACITY=48',c)
                    self.assertIn('mr_plan=',c)
            spec['seconds'] = 0
            self.assertEqual(planner_build.select_retention_bundle(manifest)[1]['retention_selection']['index'],0)
            spec['seconds'] = 1
            spec['service']['pages'] = 8
            with self.assertRaisesRegex(ValueError,'pages or landings'):
                planner_build.select_retention_bundle(manifest)
            spec['service']['pages'] = 4
            spec['positions'][0] = 2
            with self.assertRaisesRegex(ValueError,'fanout'):
                planner_build.select_retention_bundle(manifest)
            spec['positions'][0] = 1
            saved_windows = grant['windows']
            grant['windows'] = []
            with self.assertRaises(ValueError):
                planner_build.select_retention_bundle(manifest)
            grant['windows'] = saved_windows
            other = json.loads(original(bundles[1]))
            other['extra_unmatched_configuration'] = True
            def changed_bundle(path,*args,**kwargs):
                if path.resolve() == bundles[1]:
                    return json.dumps(other)
                return read(path,*args,**kwargs)
            with patch.object(Path,'read_text',changed_bundle), self.assertRaises(ValueError):
                planner_build.select_retention_bundle(manifest)
            with patch('token_search_v6.prefix_costs', side_effect=lambda model,cuts,service:
                       {i:{0:1000,16:1000,28:1000} for i in range(len(model['expert_layers']))}):
                tied = planner_build.select_retention_bundle(manifest)[1]['retention_selection']
                self.assertEqual((tied['index'],tied['reason']),(0,'incumbent on tie'))
            normal = planner_build.select_retention_bundle(manifest)[1]['retention_selection']['warm_ticks']
            placement_path = (bundles[0].parent/config['inputs']['placement']).resolve()
            placement_doc = json.loads(original(placement_path))
            placement_doc['placement']['slots'].reverse()
            def shuffled(path,*args,**kwargs):
                if path.resolve() == placement_path:
                    return json.dumps(placement_doc)
                return read(path,*args,**kwargs)
            with patch.object(Path,'read_text',shuffled):
                self.assertEqual(planner_build.select_retention_bundle(manifest)[1]
                                 ['retention_selection']['warm_ticks'], normal)
            spec['setup_ticks'] = dict(partial=0)
            with self.assertRaisesRegex(ValueError,'setup'):
                planner_build.select_retention_bundle(manifest)


if __name__ == '__main__':
    unittest.main()
