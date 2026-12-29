"""The production builder must consume one consistent planner export."""
import json
import unittest

import planner_build as entry


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.cold = dict(image='x', landing=[32, 96], groups=[
            dict(id='m', layer=7, role='other', requests=[{}, {}])])
        self.waves = [dict(layer=7, role='other', packets=[{}, {}])]
        self.chunk = dict(id='m', first=0, count=2, backend='split')
        first = ['SD_ISSUE', 'SD_READY', 'PI_ISSUE', 'PI_JOIN_RESTORE']
        seq = [(0, op) for op in first] + [(1, first[0]), (0, 'USE'), (0, 'RELEASE')]
        seq.extend((1, op) for op in first[1:]+['USE','RELEASE'])
        self.chunk['actions'] = [[i, op, i, 0] for i, op in seq+[(0,'KEEP'),(1,'KEEP')]]
        self.split = dict(schema='tick-split-v1', image='x', landing=[32, 96],
                          chunks=[self.chunk])

    def test_split_choice_changes_order(self):
        self.assertEqual(entry.reconcile_split(self.split, self.cold, self.waves)['planned_early_sd'], 1)
        self.chunk.update(backend='compound', actions=[])
        self.assertEqual(entry.reconcile_split(self.split, self.cold, self.waves)['planned_early_sd'], 0)

    def test_partial_or_early_publish(self):
        a = self.chunk['actions']
        a[-3], a[-2] = a[-2], a[-3]
        self.assertRaises(ValueError, entry.reconcile_split, self.split, self.cold, self.waves)
        self.split['chunks'] = []
        self.assertRaises(ValueError, entry.reconcile_split, self.split, self.cold, self.waves)


class DevelopmentTest(unittest.TestCase):
    def setUp(self):
        bundle = entry.DEFAULT
        if not bundle.is_file():
            self.skipTest("requires the deployed development bundle")
        paths = json.loads(bundle.read_text())['inputs']
        self.docs = [json.loads((bundle.parent / paths[name]).read_text())
                     for name in ('placement', 'whole-schedule', 'token-waves', 'mixed-issue-plan')]

    def test_selection(self):
        self.assertEqual(entry.reconcile(*self.docs)['matrices'], len(self.docs[2]['waves']))
        self.docs[0]['selection']['index'] = -1
        self.assertRaisesRegex(ValueError, 'feasible', entry.reconcile, *self.docs)

    def test_action_order(self):
        self.docs[2]['waves'][0]['actions'].reverse()
        self.assertRaisesRegex(ValueError, 'action order', entry.reconcile, *self.docs)

    def test_link(self):
        self.docs[1]['layout'][1][0] += 64
        self.assertRaisesRegex(ValueError, 'landings', entry.reconcile, *self.docs)

    def test_packet(self):
        self.docs[2]['waves'][0]['packets'][0]['valid'] -= 1
        self.assertRaisesRegex(ValueError, 'transfer', entry.reconcile, *self.docs)


if __name__ == '__main__':
    unittest.main()

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
