import unittest
from fake_reaper_unclean import OfflineReaper

def listing(key, ids):
    return (200, {key:[{'id':i} for i in ids], 'pagination':{'hasNextPage':False,'nextCursor':None}})

class FakeProvider:
    def __init__(self, ids, failure=None): self.ids=set(ids); self.failure=failure; self.deleted=[]; self.reads=0
    def pods(self):
        self.reads+=1
        if self.failure=='network': raise TimeoutError()
        if self.failure=='malformed': return (200,{})
        if self.failure=='verify' and self.reads>1: raise TimeoutError()
        return listing('pods',self.ids)
    def volumes(self): return listing('networkVolumes',[])
    def delete_exact(self,pid):
        self.deleted.append(pid)
        if self.failure=='delete': raise TimeoutError()
        self.ids.discard(pid)

class Tests(unittest.TestCase):
    def test_unknown_create_stops_even_with_late_visible_pod(self):
        p=FakeProvider({'late','unrelated'}); r=OfflineReaper({'n':{'deadline':1,'pod_id':None}},p)
        self.assertFalse(r.tick(3)); self.assertEqual(p.deleted,[]); self.assertEqual(p.reads,0)
    def test_expired_only_and_unrelated_preserved(self):
        p=FakeProvider({'owned','future','unrelated'}); r=OfflineReaper({'a':{'deadline':1,'pod_id':'owned'},'b':{'deadline':9,'pod_id':'future'}},p)
        self.assertFalse(r.tick(3)); self.assertEqual(p.deleted,['owned']); self.assertEqual(p.ids,{'future','unrelated'}); self.assertEqual(r.events[-1],'pods_absent_release_unqualified')
    def test_network_and_malformed_fail_closed(self):
        for failure in ('network','malformed'):
            with self.subTest(failure=failure):
                p=FakeProvider({'owned'},failure); r=OfflineReaper({'a':{'deadline':1,'pod_id':'owned'}},p)
                self.assertFalse(r.tick(2)); self.assertEqual(p.deleted,[])
    def test_ambiguous_delete_and_verify_never_release(self):
        for failure in ('delete','verify'):
            with self.subTest(failure=failure):
                p=FakeProvider({'owned'},failure); r=OfflineReaper({'a':{'deadline':1,'pod_id':'owned'}},p)
                self.assertFalse(r.tick(2)); self.assertEqual(p.deleted,['owned']); self.assertIn(r.events[-1],('delete_unknown','verification_unknown'))
if __name__=='__main__': unittest.main()
