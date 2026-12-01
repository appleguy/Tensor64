import json
import tempfile
import unittest
from pathlib import Path
import campaign_guard_unclean as g

class TestGuard(unittest.TestCase):
    def journal(self, rows):
        f = tempfile.NamedTemporaryFile(mode='w', delete=False)
        self.addCleanup(Path(f.name).unlink)
        f.write('\n'.join(rows) + '\n'); f.close()
        return f.name
    def test_corrupt_wrong_campaign_and_duplicate_intent_fail(self):
        intent = json.dumps({'campaign':'c','name':'n','event':'intent','deadline':1})
        for rows in ([intent, '{'], [intent, intent], [intent, json.dumps({'campaign':'other'})]):
            with self.subTest(rows=rows), self.assertRaises(g.Uncertain): g.read_journal(self.journal(rows), 'c')
    def test_late_create_stays_unresolved(self):
        p=self.journal([json.dumps({'campaign':'c','name':'n','event':'intent','deadline':1})])
        states=g.read_journal(p,'c')
        with self.assertRaises(g.Uncertain): g.expired_ids(states,10)
        self.assertFalse(g.release_allowed(states,set(),set(),set(),True))
    def test_exact_id_and_deadline(self):
        states={'n':{'deadline':5,'pod_id':'owned'}}
        self.assertEqual(g.expired_ids(states,4),set())
        self.assertEqual(g.expired_ids(states,5),{'owned'})
        self.assertFalse(g.release_allowed(states,{'owned','unrelated'},set(),set(),True))
        self.assertTrue(g.release_allowed(states,{'unrelated'},set(),set(),True))
    def test_inventory_fail_closed(self):
        for status,body in [(200,{}),(204,{}),(200,{'pods':[],'pagination':{'hasNextPage':True,'nextCursor':'x'}}),(200,{'pods':[{}],'pagination':{'hasNextPage':False,'nextCursor':None}}),(0,{})]:
            with self.subTest(body=body), self.assertRaises(g.Uncertain): g.inventory_ids(status,body,'pods')
    def test_volume_and_create_closure(self):
        states={'n':{'deadline':1,'pod_id':'owned'}}
        self.assertFalse(g.release_allowed(states,set(),set(),None,True))
        self.assertFalse(g.release_allowed(states,set(),{'vol'},{'vol'},True))
        self.assertFalse(g.release_allowed(states,set(),set(),set(),False))
        self.assertTrue(g.release_allowed(states,set(),{'unrelated'},{'vol'},True))
if __name__ == '__main__': unittest.main()
