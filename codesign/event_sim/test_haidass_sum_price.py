"""Artificial HVS captures exercise the physical scoring contract."""
import unittest
from . import haidass_sum_price as s
from .test_haidass_vocab_pipeline_calendar import fixture, timing


def sample():
    cuts = fixture()["cuts"]
    for j, c in enumerate(cuts):
        c["piece"] = j
    cases = []
    for i,a in enumerate(s.ORDER):
        c = timing("p",i,s.MASK-90000)
        c.update(arm=a,warmup=int(i<3),check=dict(winner=1138, ok=1, scores=256,
                         dots=0 if a=="t" else 4096,sums=256 if a=="t" else 0))
        for j,p in enumerate(c["pi"]):
            p.update(piece=j,begin=(p["len1"]-p["issue"])&s.MASK)
        for j,b in enumerate(c["bands"]):
            b.update(band=j,enqueue=830,flush_ticks=35,
                     wait_ticks=(b["done"]-b["wait"])&s.MASK,invalidate=1750,fold=19750)
        cases.append(c)
    hand = {a:dict(arm=a,mode="boot",armed=0,tuple=15,pi_before=0,pi_after=0,
                    pi_irq_before=1,pi_irq_after=1,fast=0x5b000000,trace=0x08000000,ok=1)
            for a in s.ARMS}
    audit = {a:dict(arm=a,bands=9,dots=0 if a=="t" else 18432,
                    sums=1152 if a=="t" else 0,scores=1152,raw_bad=0,score_bad=0,
                    band_bad=0,act_bad=0,guard_bad=0,winner=1138,ok=1) for a in s.ARMS}
    return dict(timing_usable=True,mode="image_c",plan=dict(arms=s.ORDER),cuts=cuts,
                profiles=[],cases=cases,image=dict(boot=15),audit=audit,audit_restore=hand,
                edge=dict(raw=2048,sums=128,scores=128,tie=0,raw_bad=0,sum_bad=0,
                          score_bad=0,guard_bad=0,ok=1),
                boot=dict(build="hvs28r1",schema=1),measured_ids=list(range(3,12)),
                warmup_ids=[0,1,2], terminal="HVS,END,mode=image_c,cases=12,errors=0,restored=1")


class SumPrice(unittest.TestCase):
    def test_pair_orders_and_clock_conservation(self):
        result = s.summed(sample(),s.PIN)
        self.assertEqual(result["metrics"]["p_minus_t_wall"],0)
        self.assertEqual([r["ids"] for r in result["pairs"]["p_minus_t"]],[[3,4],[8,6],[10,11]])
        for row in result["samples"]:
            self.assertEqual(sum(row[k] for k in ("command","late","last_fold","outside")),row["wall"])
            self.assertEqual(row["nested"]+row["last_fold"],row["fold"])
        self.assertEqual([r["release"] for r in result["ownership"][4]],[0,0,0,0,0,0,1,2,3])

    def test_busy_wire_extends_only_own_measured_gate(self):
        r=sample()
        row=r["cases"][4]
        pi=row["pi"][-1]
        pi.update(idle=row["tail"]["ready0"]+20,busy_lo=row["tail"]["ready0"]+11)
        sample4=s.summed(r,s.PIN)["samples"][4]
        self.assertEqual((sample4["late"],sample4["lower_ready"],sample4["upper_ready"]),(20,11,20))

    def test_reject_edge_or_profile_loss(self):
        bad=sample()
        bad["edge"]["tie"]=1
        with self.assertRaisesRegex(ValueError,"edge"):
            s.summed(bad,s.PIN)
        bad=sample()
        bad["audit_restore"]["r"]["armed"]=1
        with self.assertRaisesRegex(ValueError,"handback"):
            s.summed(bad,s.PIN)

    def test_reject_gate_after_consumer(self):
        bad=sample()
        bad["cases"][7]["pi"][1]["idle"]=bad["cases"][7]["bands"][1]["submit"]
        with self.assertRaisesRegex(ValueError,"wire clock"):
            s.summed(bad,s.PIN)


if __name__=="__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.268
