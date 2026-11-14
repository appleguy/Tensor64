import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import threading
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import patch
import pair_runner as p

class Adapter:
    def __init__(self, root, fail=None, sleep=0):
        self.root, self.fail, self.sleep = root, fail, sleep
        self.calls, self.events = [], []
        self.trace = root/'trace'
    def guard(self, name):
        self.calls.append(name)
        if self.fail == name: raise ValueError(name)
    def admission(self, d): self.guard('admission')
    def original_receipts(self, d): self.guard('original')
    def runtime(self, d): self.guard('runtime')
    def canonical_inputs(self, d): self.guard('canonical')
    def cache_inputs(self, d): self.guard('cache')
    def vacancy(self, d): self.guard('vacancy')
    def vacancy_for_owner(self, o, d): self.guard('owned_vacancy')
    def checkpoint(self, a, d): self.guard('checkpoint')
    def reserve(self, a, d):
        self.guard('reserve'); (self.root/'outbox').mkdir(); return 'owner'
    def outbox_root(self, owner): return self.root/'outbox'
    def send_notice(self, event, deadline):
        self.events.append((event['arm'],event['event']))
        if self.fail == 'send': raise RuntimeError('mail offline')
    def plans(self, attempt):
        self.guard('plans')
        result=[]
        for arm in p.ARMS:
            commands=[]
            for stage in p.STAGES:
                code = 'import time;time.sleep(%s);open(%r,"a").write(%r);raise SystemExit(%s)' % (
                    self.sleep, str(self.trace), arm+':'+stage+'\n', int(self.fail == arm+':'+stage))
                commands.append({'name':stage,'argv':[sys.executable,'-c',code]})
            result.append({'arm':arm,'cwd':str(self.root),'environment':{},'commands':commands})
        return result
    def start_arm(self, o, a): self.guard('start:'+a)
    def log(self, o, a, s): return open(self.root/(a+'-'+s+'.log'),'xb')
    def check_outputs(self, o, a, plan): self.guard('output:'+a); return {'arm':a}
    def mirror_and_verify(self, o, a, result, d): self.guard('mirror:'+a)
    def release(self, o, d): self.guard('release')
    def cancelled(self, o): return (self.root/'cancel').exists()

class PairTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
    def test_default_and_explicit_execution_are_fail_closed(self):
        src=Path(p.__file__)
        default=subprocess.run([sys.executable,str(src)],capture_output=True,text=True,check=True)
        self.assertIn('non-executing', default.stdout)
        actual=subprocess.run([sys.executable,str(src),'--execute'],capture_output=True,text=True)
        self.assertNotEqual(actual.returncode,0); self.assertIn('not connected',actual.stderr)
    def test_real_component_wiring_uses_pinned_panel_inputs(self):
        plans = p.component_plans(str(self.root/'cache'), str(self.root/'attempts'),
                                  str(self.root/'venv/bin/python'), 'abc12345')
        self.assertEqual([x['arm'] for x in plans], list(p.ARMS))
        with patch.object(p, 'check_output_identity', return_value={'ok': True}) as check:
            self.assertEqual(p.component_output_check(self.root/'cache', 'sqqwen', plans[0]), {'ok': True})
            self.assertEqual(check.call_args.kwargs['panel_source'], self.root/'cache/original/t/sft_panel_x.py')
            self.assertEqual(check.call_args.kwargs['loop_questions'], self.root/'cache/original/t/loop_eval_questions.jsonl')

    def test_real_subprocess_sequence_and_mirror_before_end(self):
        a=Adapter(self.root)
        self.assertEqual(p.run_pair(a,'abc12345',time.monotonic()+10)['completed'],list(p.ARMS))
        self.assertEqual(self.root.joinpath('trace').read_text().splitlines(),[x+':'+s for x in p.ARMS for s in p.STAGES])
        self.assertCountEqual(a.events,[(x,'END SUCCESS') for x in p.ARMS]+[('pair','RELEASE')]); self.assertEqual(a.calls[-1],'release')
        self.assertIn('mirror:sqqwen',a.calls); self.assertIn('mirror:sqnemo',a.calls)
    def test_subprocess_pair_with_byte_verified_mirror(self):
        from output_mirror import snapshot
        class MirroringAdapter(Adapter):
            def __init__(self, root):
                super().__init__(root)
                self.dest = root/'nvm-fixture'
                self.dest.mkdir()
            def start_arm(self, o, a):
                super().start_arm(o, a)
                (self.root/a).mkdir()
            def log(self, o, a, stage):
                return open(self.root/a/(stage+'.log'), 'xb')
            def mirror_and_verify(self, o, a, result, deadline):
                super().mirror_and_verify(o, a, result, deadline)
                files = p.component_mirror(self.root/a, self.dest, a, deadline)
                self.asserted = bool(files)
        a=MirroringAdapter(self.root)
        result=p.run_pair(a,'abc12345',time.monotonic()+10)
        self.assertEqual(result['completed'],list(p.ARMS))
        for arm in p.ARMS:
            self.assertEqual(sorted(f.name for f in (self.root/arm).iterdir()),
                             sorted(f.name for f in (a.dest/arm).iterdir()))
            for log in (self.root/arm).iterdir():
                self.assertEqual(log.read_bytes(), (a.dest/arm/log.name).read_bytes())
        self.assertEqual(self.root.joinpath('trace').read_text().splitlines(),
                         [x+':'+stage for x in p.ARMS for stage in p.STAGES])

    def test_mirror_subprocess_deadline_only_kills_owned_work(self):
        script = self.root/'hung-mirror.py'
        script.write_text('import time; time.sleep(10)')
        other = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(5)'], start_new_session=True)
        try:
            from owned_process import DeadlineExpired
            with patch.object(p, 'MIRROR_SCRIPT', script), self.assertRaises(DeadlineExpired):
                p.component_mirror(self.root/'unused-source', self.root/'unused-target', 'sqqwen',
                                   time.monotonic()+.2)
            self.assertIsNone(other.poll())
        finally:
            other.terminate()
            other.wait(timeout=3)

    def test_mirror_subprocess_cancel_only_kills_owned_work(self):
        script = self.root/'hung-mirror.py'
        script.write_text('import time; time.sleep(10)')
        marker = self.root/'cancel'
        timer = threading.Timer(.2, marker.touch)
        timer.start()
        try:
            from owned_process import Cancelled
            with patch.object(p, 'MIRROR_SCRIPT', script), self.assertRaises(Cancelled):
                p.component_mirror(self.root/'unused-source', self.root/'unused-target', 'sqqwen',
                                   time.monotonic()+5, cancelled=marker.exists)
        finally:
            timer.join()

    def test_subprocess_mirror_corruption_keeps_error_and_partial(self):
        from output_mirror import snapshot
        class BrokenMirror(Adapter):
            def __init__(self, root):
                super().__init__(root)
                (root/'canonical').mkdir()
            def start_arm(self, o, a):
                super().start_arm(o, a)
                (self.root/a).mkdir()
            def log(self, o, a, stage):
                return open(self.root/a/(stage+'.log'), 'xb')
            def mirror_and_verify(self, o, a, result, deadline):
                with patch('output_mirror._hash', return_value='bad'):
                    snapshot(self.root/a, self.root/'canonical', a, deadline)
        a=BrokenMirror(self.root)
        with self.assertRaisesRegex(ValueError, 'mirror byte mismatch'):
            p.run_pair(a,'abc12345',time.monotonic()+10)
        self.assertTrue((self.root/'canonical'/'sqqwen').is_dir())
        self.assertNotIn('start:sqnemo', a.calls)
        self.assertCountEqual(a.events, [(x, 'ERROR') for x in p.ARMS]+[('pair','RELEASE')])

    def test_subprocess_mirror_rejects_symlink_without_overwriting(self):
        from output_mirror import snapshot
        class UnsafeMirror(Adapter):
            def __init__(self, root):
                super().__init__(root)
                (root/'canonical').mkdir()
            def start_arm(self, o, a):
                super().start_arm(o, a)
                (self.root/a).mkdir()
            def log(self, o, a, stage):
                return open(self.root/a/(stage+'.log'), 'xb')
            def mirror_and_verify(self, o, a, result, deadline):
                (self.root/a/'zlink').symlink_to(self.trace)
                snapshot(self.root/a, self.root/'canonical', a, deadline)
        a=UnsafeMirror(self.root)
        with self.assertRaisesRegex(ValueError, 'unsafe source entry'):
            p.run_pair(a,'abc12345',time.monotonic()+10)
        with self.assertRaises(FileExistsError):
            snapshot(self.root/'sqqwen', self.root/'canonical', 'sqqwen', time.monotonic()+5)
        self.assertNotIn('start:sqnemo', a.calls)

    def test_all_guard_failures_precede_expensive_subprocess(self):
        for guard in ('admission','original','runtime','canonical','cache','vacancy'):
            with self.subTest(guard=guard):
                a=Adapter(self.root,guard)
                with self.assertRaises(ValueError): p.run_pair(a,'abc12345',time.monotonic()+5)
                self.assertFalse(a.trace.exists())
    def test_allocation_record_errors_stop_before_subprocess(self):
        from allocation_record import validate, GPU, HOLDER
        now = datetime.now(timezone.utc)
        record = dict(holder=HOLDER, gpu_uuid=GPU, source_role='lead-lite', message_id='test-message',
                      starts_at=(now-timedelta(minutes=1)).isoformat(),
                      ends_at=(now+timedelta(minutes=5)).isoformat())
        class RecordAdapter(Adapter):
            def admission(self, deadline):
                p.validate_allocation_record(record, now=now, deadline=now+timedelta(minutes=1))
        for key, value in [('gpu_uuid','wrong'), ('holder','other'), ('source_role','other'),
                           ('message_id',''), ('ends_at',(now-timedelta(seconds=1)).isoformat())]:
            with self.subTest(key=key):
                old=record[key]; record[key]=value
                try:
                    with self.assertRaises(ValueError): p.run_pair(RecordAdapter(self.root),'abc12345',time.monotonic()+5)
                    self.assertFalse((self.root/'trace').exists())
                finally:
                    record[key]=old
        self.assertFalse(validate(record, now=now, deadline=now+timedelta(minutes=1))['authorization'])

    def test_registry_mismatch_or_expiry_rejected_before_commands(self):
        from registry_lease import CONDITION
        from allocation_record import HOLDER
        now=datetime.now(timezone.utc)
        lease=dict(host='fixturehost', gpu='fixturegpu', owner=HOLDER, token='a'*32,
                   release_condition=CONDITION, acquired_at=(now-timedelta(minutes=1)).isoformat(),
                   expires_at=(now+timedelta(minutes=2)).isoformat())
        path=self.root/'fixturehost--fixturegpu.json'
        path.write_text(json.dumps(lease))
        (self.root/'fixturehost--fixturegpu.json.lock').touch()
        class LeaseAdapter(Adapter):
            def admission(self, deadline):
                p.component_registry_lease(self.root, lease, now=now, deadline=now+timedelta(minutes=1))
        self.assertFalse(p.component_registry_lease(self.root, lease, now=now,
                         deadline=now+timedelta(minutes=1))['authorization'])
        for field, value in [('token','b'*32), ('owner','wrong'),
                             ('expires_at',(now-timedelta(seconds=1)).isoformat())]:
            current=dict(lease, **{field:value}); path.write_text(json.dumps(current))
            with self.subTest(field=field), self.assertRaises(ValueError):
                p.run_pair(LeaseAdapter(self.root),'abc12345',time.monotonic()+5)
            self.assertFalse((self.root/'trace').exists())
        path.write_text(json.dumps(lease))
        import fcntl
        with (self.root/'fixturehost--fixturegpu.json.lock').open('r') as held:
            fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                p.component_registry_lease(self.root, lease, now=now, deadline=now+timedelta(minutes=1))
        with self.assertRaises(ValueError):
            p.component_registry_lease(self.root, lease, now=now+timedelta(minutes=3),
                                       deadline=now+timedelta(minutes=4))

    def test_stage_failure_and_output_mirror_failure_release(self):
        for fail in ('sqqwen:greedy','output:sqqwen','mirror:sqqwen'):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                a=Adapter(Path(tmp).resolve(),fail)
                with self.assertRaises((ValueError,subprocess.CalledProcessError)):
                    p.run_pair(a,'abc12345',time.monotonic()+5)
                self.assertCountEqual(a.events,[(x,'ERROR') for x in p.ARMS]+[('pair','RELEASE')]); self.assertEqual(a.calls[-1],'release')
                self.assertNotIn('start:sqnemo',a.calls)
    def test_release_failure_never_announces_release(self):
        a=Adapter(self.root, fail='release')
        with self.assertRaises(ValueError): p.run_pair(a,'abc12345',time.monotonic()+10)
        self.assertEqual(len(a.events),2)
        self.assertFalse((self.root/'outbox/pair-RELEASE.json').exists())

    def test_failed_terminal_delivery_remains_retryable(self):
        a=Adapter(self.root, fail='send')
        result=p.run_pair(a,'abc12345',time.monotonic()+10)
        self.assertEqual(len(result['notices_pending']),3)
        self.assertEqual(list((self.root/'outbox').glob('*.sent')),[])
        from event_outbox import Outbox
        sent=[]
        self.assertEqual(Outbox(self.root/'outbox','abc12345').flush(lambda e,d: sent.append(e),time.monotonic()+5),[])
        self.assertEqual(len(sent),3)

    def test_cancel_owned_subprocess_delivers_error_and_releases(self):
        from owned_process import Cancelled
        a = Adapter(self.root, sleep=3)
        other = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(5)'], start_new_session=True)
        timer = threading.Timer(.25, (self.root/'cancel').touch)
        timer.start()
        try:
            with self.assertRaises(Cancelled): p.run_pair(a,'abc12345',time.monotonic()+5)
            self.assertIsNone(other.poll())
            self.assertNotIn('start:sqnemo', a.calls)
            self.assertCountEqual(a.events, [(x, 'ERROR') for x in p.ARMS] + [('pair', 'RELEASE')])
        finally:
            timer.join()
            other.terminate()
            other.wait(timeout=3)

    def test_deadline_kills_only_child_and_does_not_start_next_arm(self):
        other=subprocess.Popen([sys.executable,'-c','import time;time.sleep(5)'],start_new_session=True)
        try:
            a=Adapter(self.root,sleep=2)
            with self.assertRaises(TimeoutError): p.run_pair(a,'abc12345',time.monotonic()+0.2)
            self.assertIsNone(other.poll()); self.assertEqual(a.calls[-1],'release')
            self.assertNotIn('start:sqnemo',a.calls)
        finally:
            other.terminate(); other.wait(timeout=3)

if __name__=='__main__': unittest.main()
