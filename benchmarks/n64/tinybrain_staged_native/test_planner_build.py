"""The production builder must consume one consistent planner export."""
import json
import unittest

import planner_build as entry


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
