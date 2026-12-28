"""HCG capture arithmetic, issue order and boundaries of transfer."""
import unittest
from . import haidass_consecutive_gate as h
from .resource_dag import Task, schedule_tasks


def sequence():
    row=dict(id=3,arm="d",packs=[dict(i=0,pack0=2**32-2)])
    cmds=[dict(i=0,slab=0,piece=None,issue=0,gap=0,work=10,tail=0,after_join=2,wall=12)]
    pi=[]
    for piece in range(10,29):
        n=piece-9 if piece<23 else 14
        cmds.append(dict(i=2,slab=n,piece=piece,issue=3,gap=4,work=10,tail=0,after_join=2,wall=15))
        pi.append(dict(i=2,slab=n,piece=piece,pi=11))
    row.update(cmds=[dict(setup0=5) for _ in cmds],charged=380)
    return row,dict(commands=cmds,pi=pi,counts=dict(charged=380,prep=7,tail_m=6*19))


class Charges(unittest.TestCase):
    def test_conversion_and_wrap(self):
        profile=h.template(*sequence())
        self.assertEqual(profile["events"][0]["pack"],7)
        self.assertEqual(sum(e["total"] for e in profile["events"]),380)
        with self.assertRaises(ValueError):h.ticks(17,18)

    def test_reject_nonmatching_PI(self):
        row,parts=sequence()
        parts["pi"][2]["slab"]=8
        with self.assertRaises(ValueError):h.template(row,parts)
        row,parts=sequence()
        parts["pi"][2]["pi"]=14
        with self.assertRaises(ValueError):h.template(row,parts)

    def test_reject_second_debit(self):
        row,parts=sequence()
        parts["commands"][2]["wall"]+=1
        with self.assertRaises(ValueError):h.template(row,parts)
        row,parts=sequence()
        parts["counts"]["prep"]=6
        with self.assertRaises(ValueError):h.template(row,parts)

    def test_shared_tail(self):
        trace=h.template(*sequence())
        other=dict(id=2,events=[dict(n=14,total=23)])
        pooled=h.with_shared_tail(trace,other)
        self.assertEqual(pooled["charged"],380-6*19+23)
        self.assertEqual(len(trace["events"]),20)

    def test_scope(self):
        book={(8,4):dict(size=53664,lead=79)}
        active=dict(age=0,pack=0,lead=79,size=53664,index=8,group=4)
        self.assertEqual(h.transfer_class(active,book),"slab")
        for key in ("index","group"):
            self.assertEqual(h.transfer_class(dict(active,**{key:1}),book),"size")
        for key in ("age","pack","lead","size"):
            self.assertIsNone(h.transfer_class(dict(active,**{key:1}),book))

    def test_issue_and_return_in_summary(self):
        from collections import Counter
        from types import SimpleNamespace
        from unittest.mock import patch
        c=Counter(hcg_issue=3,hcg_work=120,hcg_return=2,hcg_debit=125)
        observed=dict(counts=c,ring=16,saved=8,slots=1)
        with patch.dict(vars(h),S=SimpleNamespace(OCC=())):
            self.assertEqual(h.summaries([observed])["hcg_return"],2)
            del c["hcg_issue"]
            with self.assertRaises(ValueError):h.summaries([observed])

    def test_shorter_cut_has_its_own_launch(self):
        book={(5,4):dict(size=8512,lead=76)}
        x=dict(group=4,index=5,lead=76,size=8512,age=0,pack=0)
        self.assertEqual(h.transfer_class(x,book),"slab")
        self.assertIsNone(h.transfer_class(dict(x,lead=79),book))

    def test_gap_before_launch(self):
        launches=[Task(f"l{k}",7,("cpu","pi")) for k in range(19)]
        events={t.name:k for k,t in enumerate(launches)}
        costs={}
        tasks=h.handoffs(launches,costs,events)
        plan=schedule_tasks(tasks,{"pi":1,"cpu":1},
            issue_ticks=lambda t,now:5 if t.name in costs else t.ticks)
        self.assertEqual(plan.resource_busy_ticks["pi"],7*19)
        self.assertEqual(plan.resource_busy_ticks["cpu"],12*19)
        for k in range(19):
            self.assertEqual(plan.span("hcg_gap@"+str(k)).end,plan.span(f"l{k}").start)
        with self.assertRaises(ValueError):h.handoffs(launches[1:],costs,events)

    def test_active_cpu_gap_keeps_predecessor(self):
        launches=[Task(f"l{k}",1,("cpu","pi"),("ready",)) for k in range(19)]
        tasks=h.handoffs(launches,{}, {t.name:k for k,t in enumerate(launches)})
        for k in range(19):
            self.assertEqual(tasks[2*k].depends_on,("ready",))
            self.assertEqual(tasks[2*k+1].depends_on,(tasks[2*k].name,))
            self.assertEqual(tasks[2*k].resources,("cpu",))

    def test_preserve_arm_medians_by_complete_trace(self):
        from unittest.mock import patch
        samples=[dict(id=i,arm="cd"[i%2],charged=(7*i)%13) for i in range(12)]
        with patch.dict(vars(h),OBS=samples):
            for arm in "cd":
                middle=h.center(arm)
                self.assertEqual(len(middle),2)
                self.assertTrue(all(m["arm"]==arm for m in middle))
                values=sorted(t["charged"] for t in samples if t["arm"]==arm)
                self.assertEqual([m["charged"] for m in middle],values[2:4])

    def test_reject_unpriced_m_or_missing_cut(self):
        row,parts=sequence()
        parts["counts"]["tail_m"]=0
        with self.assertRaises(ValueError):h.template(row,parts)
        row,parts=sequence()
        parts["commands"][5]["piece"]=None
        with self.assertRaises(ValueError):h.template(row,parts)

    def test_control_or_tail_position(self):
        self.assertEqual(h.command_key(14,1),"g1@op:14.14.rsp")
        self.assertEqual(h.command_key(13,5),"op:14.13.rsp")

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.180
