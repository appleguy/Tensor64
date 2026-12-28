"""Small synthetic tests for complete groups, releases and HGS pricing."""
import unittest
from unittest.mock import patch
from . import haidass_gate_sweep as g
from . import haidass_pair_active as hra


def synthetic():
    sites=[]
    rates=[]
    operands={}
    assigned={}
    active={}
    costs={}
    leads={}
    for n in range(14):
        name=f"g2@{n}"
        cut=None if n==0 else dict(original=100+n,dest=300+n,bytes=500+n)
        sites.append(dict(cut=cut))
        rates.append({a:dict(charged=cost+(70 if n==0 else 0),launch=5 if n else 0,
                             wire=20 if n else 0,run=cost-(5 if n else 0),wall=cost,setup=10,
                             prep=70 if n==0 else 0,wait=60,tail=0)
                      for a,cost in (("c",160),("d",100))})
        operands[n]=dict(name=name,bank=True,source=True,base=n,out=n+1)
        assigned[name]=(None,"gate",2,n,None,30 if n==0 else 0)
        costs[name]=200
        if n:
            active[name]=dict(age=0,pack=False,cart=100+n,dest=300+n,size=500+n,lead=79,
                              launch=f"launch{n}",wire=f"wire{n}",match=None)
            costs[f"launch{n}"]=leads[n]=79
            costs[f"wire{n}"]=30
    ref=dict(operands=operands,assigned=assigned,costs=costs,marks={},local=True)
    return dict(sites=sites,rates=rates),leads,ref,active


class Matching(unittest.TestCase):
    def test_each_trigger_required(self):
        score,leads,ref,active=synthetic()
        for field in ("cart","dest","size","lead","age","pack"):
            active["g2@5"][field]+=1
            ledger=g.classify(active,ref["operands"],score["sites"],leads)
            self.assertEqual(sum(x["exact"] for x in ledger),13)
            active["g2@5"][field]-=1
        ref["operands"][6]["bank"]=False
        self.assertFalse(g.classify(active,ref["operands"],score["sites"],leads)[6]["exact"])

    def test_alternative_layout_and_zero_partial_credit(self):
        score,leads,ref,active=synthetic()
        with patch.dict(vars(g),A=hra,SCORE=score,LEADS=leads):
            b=g.Binding("d")
            prices,joins,_,selected,c,prefixes=b("direct","c",ref,active)
            self.assertFalse(joins or prefixes)
            self.assertEqual((len(selected),c["exact"],c["sweeps"]),(13,14,1))
            self.assertEqual((prices["launch2"],prices["wire2"],prices["g2@2"]),(5,20,95))
            self.assertEqual((prices["g2@0"],c["hgs_quotes"]),(170,1470))
            self.assertEqual(c["hgs_delta"],1470-14*200-13*79)
            # C has a CPU-only preparation. D reserves both engines.
            self.assertEqual(g.Binding("c")("direct","c",ref,active)[-1],{"g2@0":70})
            ref["operands"][0]["source"]=False
            prices,_,_,selected,c,prefixes=b("direct","c",ref,active)
            self.assertFalse(prices or selected)
            self.assertEqual((c["exact"],c["possible"]),(0,13))
            self.assertEqual(prefixes,{"g2@0":30})

    def test_no_double_repricing_of_serial_neighbors(self):
        score,leads,ref,active=synthetic()
        ref["operands"][0]["source"]=False
        stream=[dict(name=f"wire{j}") for j in range(29)]
        with patch.dict(vars(g),A=hra,SCORE=score,LEADS=leads,PROFILE=[dict(board={"d":stream})]):
            prices,_,_,selected,c,_=g.Binding("d","size")("direct","c",ref,active)
            self.assertEqual(c["by_size"],3)
            self.assertEqual(set(selected),{"g2@10","g2@12","g2@13"})
            self.assertNotIn("wire11",prices)

    def test_correlated_pair_sensitivity(self):
        pairs=[dict(ids=[j,j+1],difference=dict(wide_paid=j*14)) for j in (10,8,4,6,2,12)]
        sites=[dict(paired=dict(pairs=[dict(ids=p["ids"],difference=dict(charged=p["ids"][0]))
                                        for p in pairs])) for _ in range(14)]
        physical=dict(paired=dict(pairs=pairs),sites=sites)
        for label,n in (("low",2),("mid",6),("high",12)):
            ids,v=g.observed_pair_deltas(physical,label)
            self.assertEqual(ids,[n,n+1])
            self.assertEqual(v,[n]*14)

    def test_serial_wait_and_local_idle_basis_are_distinct(self):
        score,leads,ref,active=synthetic()
        ref["operands"][0]["bank"]=False
        ref["idle"]={name:206 for name in ref["assigned"]}
        for entry in active.values():entry["left"]=35
        with patch.dict(vars(g),A=hra,R=hra,SCORE=score,LEADS=leads), patch.dict(
                vars(hra),READOUT={"delta":{"charged":10,"wall":10}}):
            b=g.Binding("d","drain_idle")
            b.vector=[20]*14
            prices,joins,_,_,c,prefix=b("direct","p",ref,active)
            self.assertEqual(prices["g2@0"],190)
            self.assertEqual(prices["g2@1"],186)
            self.assertEqual(c["idle_basis"],4*13)
            self.assertEqual(c["join_ticks"],35*13)
            self.assertEqual(joins,prefix)
            self.assertNotIn("g2@0",joins)

    def test_neighbor_scratch(self):
        for groups in (5,6):
            for arm in ("c","d","p"):
                for choice in "cd":
                    if groups==6 and arm!="c" and choice=="c":
                        # A g4/g5 paired panel aliases 512 bytes of a restored
                        # g2 c panel, so an unpriced mixed arm must be rejected.
                        with self.assertRaisesRegex(ValueError,"panel overlap"):
                            g.panel_lifetimes(groups,arm,choice)
                        continue
                    panels=g.panel_lifetimes(groups,arm,choice)
                    self.assertTrue(all(a[1]<=b[0] for a,b in zip(panels,panels[1:])))
                    self.assertEqual(sum(stop-start for start,stop,n in panels if n in (2,3)),
                                     8192 if choice=="c" else 8448)


if __name__=="__main__":unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.158
