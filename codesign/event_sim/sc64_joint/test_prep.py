"""Synthetic first-down gate exits and mandatory computation."""
import unittest
from dataclasses import replace

from .ledger import Layer, carry_brackets, ticks
from .prep_probe import locate, probe
from .activation_score import prior_launch
from .prep_score import analyze
from .idle_spacing import shorter, reduction
from .idle_score import compare


def minimal():
    actions = (
        (0,0,0,10,0,1,0,0,0,0,0),
        (1,0,0,10,0,0,0,0,0,0,0),
        (2,1,135,10,1,1,130,0,0,0,0),
        (3,0,1,40,1,0,0,0,0,0,0),
    )
    part = (0,18944,1,888*512,0,888*512,888*512+18944,0)
    return Layer(0,0,0,206,(10,20),(),(part,),actions,
                 ((0,10),(10,20),(155,165),(166,206)))


class Gate(unittest.TestCase):
    def test_trim_idle_only(self):
        base = minimal()
        early = (2,0,40,10,3,1,40,0,0,0,0)
        demand = (2,1,7000,333,10,2,1200,0,0,0,0)
        layer = replace(base,period=(333,6370),early=3,early_period=2694,
                        actions=(early,demand))
        self.assertIs(shorter(layer,50),layer)
        short = shorter(layer,0)
        self.assertEqual(short.actions[0],early)
        self.assertEqual(short.period,(333,6370-reduction(0)))
        self.assertEqual(short.actions[1][2],7000-reduction(0))
        self.assertEqual(short.actions[1][3:],demand[3:])
        self.assertEqual((reduction(0),reduction(25)),(4998,2500))
        log = dict(posts=[dict(first=0,tail=3),dict(first=3,tail=10)],
                   idle=[{"iterations":1}],pi=[],sd=[])
        compare(layer,short,log,log)
        broken = (*short.actions[1][:6],1199,*demand[7:])
        with self.assertRaisesRegex(ValueError,"changed required work"):
            compare(layer,replace(short,actions=(early,broken)),log,log)
        with self.assertRaisesRegex(ValueError,"earlier service"):
            compare(layer,short,log,dict(log,idle=[{"iterations":2}]))
        with self.assertRaisesRegex(ValueError,"required compute"):
            shorter(replace(layer,actions=(early,(*demand[:2],5000,*demand[3:]))),0)

    def test_consume_read_can_already_authorize_carry(self):
        base = minimal()
        layer = replace(base,cursor=40,reference=((0,10),(ticks(5),ticks(10))))
        prior = dict(start=5,end=10,head=52)
        native = dict(head_reads=[prior])
        sample = dict(start=18,returned=20,end=22,seen=12,action=1,kind=1)
        sd = dict(head=17,visible=22)
        def run(carry=True):
            return prior_launch(layer,native,0,1,sample,sd,12,carry)
        self.assertEqual(run()["predicted"],12)
        native["activation_enabled"]=False
        self.assertEqual(run(False)["seen"],12)
        with self.assertRaisesRegex(ValueError,"prior-read"):
            run()
        del native["activation_enabled"]
        with self.assertRaisesRegex(ValueError,"prior-read"):
            run(False)
        sample["seen"]=11
        with self.assertRaisesRegex(ValueError,"prior-read"):
            run()
        prior["head"]=51
        with self.assertRaisesRegex(ValueError,"prior-read"):
            run(False)
        sd["visible"]=29
        self.assertEqual(run(False)["seen"],11)

    def test_activation_lead_and_join(self):
        packet = dict(overlap="activation",band=16,part=0,size=18944,rank=0,
                      issue_span=[100,115],activation=[115,230],join_span=[240,255],
                      wire=[110,240],issue=100,finish=240,joined=255)
        observed = carry_brackets(packet,{}, {(0,115,230)})
        self.assertEqual(observed,(ticks(110)-ticks(100),ticks(255)-ticks(240)))
        with self.assertRaisesRegex(ValueError,"invalid activation"):
            carry_brackets(packet,{}, {(1,115,230)})
        with self.assertRaisesRegex(ValueError,"invalid activation"):
            carry_brackets(dict(packet,join_span=[230,255]),{}, {(0,115,230)})

    def test_preserve_compute(self):
        base = minimal()
        armed,marks,n = probe(base,[(0,120,145)],(9,7))
        self.assertEqual((marks,n),([(0,136,161)],1))
        self.assertEqual(locate(armed,marks[0]),(2,4,0))
        self.assertEqual(armed.actions[2][2:4],(109,7))
        self.assertEqual(armed.actions[3][2:7],(35,10,1,1,30))
        self.assertEqual(armed.reference[3:],((171,181),(182,222)))
        self.assertEqual((armed.descriptors,armed.fragments),(base.descriptors,base.fragments))
        self.assertEqual(armed.actions[3][6],base.actions[2][6]-100)

    def test_reject_unposted_or_removed_activation(self):
        base = minimal()
        with self.assertRaisesRegex(ValueError,"not posted"):
            locate(replace(base,actions=((0,)*11,)+base.actions[1:]),(0,120,145))
        with self.assertRaisesRegex(ValueError,"not bounded"):
            locate(base,(0,120,151))

    def test_unseen_internal_head_is_not_a_release(self):
        base = minimal()
        observed = dict(
            reads=[dict(action=1,kind=1,start=10,end=20,seen=0)],
            pi=[dict(action=-1,rank=0,joined=10,ack=888*512),
                dict(action=3,rank=0,ack=888*512+18944,need=1,size=18944,
                     issue=166,launch=166,end=206,joined=206)],
            sd=[dict(posted=10,head=51,visible=165)],
            idle=[dict(action=2,start=20,required=130,end=165,iterations=1)])
        row, = analyze(base,[(0,120,145)],observed,0)
        self.assertFalse(row["ready"])
        self.assertEqual(row["head_gap"],-69)
        observed["reads"][0]["seen"] = 1
        with self.assertRaisesRegex(ValueError,"stale"):
            analyze(base,[(0,120,145)],observed,0)
