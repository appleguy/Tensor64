from pathlib import Path
import tempfile
import time
import unittest
import event_outbox as m

class OutboxTest(unittest.TestCase):
    def test_failure_retry_and_no_premark(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); out=m.Outbox(root,'abc12345')
            out.queue('sqqwen','END SUCCESS'); calls=[]
            def fail(event, deadline):
                calls.append(event); self.assertFalse((root/'sqqwen-END-SUCCESS.sent').exists()); raise RuntimeError('fail')
            self.assertEqual(out.flush(fail,time.monotonic()+5),['sqqwen-END-SUCCESS'])
            self.assertEqual(len(calls),3); self.assertFalse((root/'sqqwen-END-SUCCESS.sent').exists())
            def ok(event, deadline): calls.append(event)
            self.assertEqual(out.flush(ok,time.monotonic()+5),[])
            self.assertEqual(out.flush(ok,time.monotonic()+5),[]); self.assertEqual(len(calls),4)
    def test_event_collision_and_deadline_preserve_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve(); out=m.Outbox(root,'abc12345')
            out.queue('pair','RELEASE')
            self.assertEqual(out.flush(lambda *_: self.fail('called'),time.monotonic()-1),['pair-RELEASE'])
            with self.assertRaises(ValueError): out.queue('sqqwen','RELEASE')
            (root/'pair-RELEASE.json').write_text('{}')
            with self.assertRaises(ValueError): out.queue('pair','RELEASE')

if __name__=='__main__': unittest.main()
