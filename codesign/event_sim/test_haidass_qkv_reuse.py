"""Small synthetic tests of HQR service boundaries, masks and pair order."""
import unittest

from codesign.event_sim import haidass_qkv_reuse as h


def case(i):
    arm=h.ORDER[i]
    origin=(1<<32)-512+i
    def t(offset):
        return (origin+offset) % (1<<32)
    fee=64 if arm=="D" else 0
    reads=[dict(wall0=t(0),pi1=t(60)),dict(wall0=t(70),pi1=t(130))]
    head=160+fee
    start=head
    slabs=[]
    for j in range(7):
        # The two warmups are intentionally slower, and D cannot change M.
        core=170 if i<2 else 120 if j==6 or arm=="C" else 100
        sp=start+20
        done=sp+core
        pi=start+80 if j<6 else start+2
        stop=max(done,pi)+5
        stamp=dict(wall0=t(start),setup0=t(start+5),setup1=t(start+15),sp0=t(sp),
                   issued=t(sp+3),pi1=t(pi),sp1=t(done),wall1=t(stop))
        slabs.append(dict(slab=j,active=int(j<6),stamp=stamp))
        start=stop+10
    return dict(id=i,arm=arm,warmup=int(i<2),reads=reads,full0=t(0),pack0=t(150),
                pack1=t(150+fee),reformat=fee,full1=t(stop),full=stop,wall=stop-head,
                charged=stop-150,slabs=slabs)


def score():
    return dict(rom_zhash=h.PIN,terminal=h.END,evidence="MEASURED-PHYS",target="haidass-qkv-reuse",
                details={arm:dict(cases=[case(i) for i in range(14) if h.ORDER[i]==arm]) for arm in "CD"})


class Service(unittest.TestCase):
    def test_wrap_and_matrix_charge(self):
        row=case(3)
        self.assertLess(row["full1"],row["full0"])
        p=h.decompose(row)
        self.assertEqual(p["preparation"],74)
        self.assertEqual(p["gaps"],60)
        self.assertEqual(p["command"],6*120+140)
        self.assertEqual(p["charged"],74+60+7*5+6*120+140)
        self.assertEqual(p["full"],p["ingress"]+p["charged"])

    def test_exposed_pi_is_not_sp_work(self):
        row=case(2)
        s=row["slabs"][1]["stamp"]
        s["pi1"]=s["sp1"]+3
        parts=h.decompose(row)
        self.assertEqual(parts["tail"],3)
        self.assertEqual(parts["slabs"][1]["service"],137)
        self.assertEqual(parts["slabs"][1]["finish"],2)

    def test_opposite_order_and_pooled_tail(self):
        prices=h.quote(score())
        self.assertEqual(prices["qkv_pack"],64)
        self.assertEqual(prices["qkv_saving"],[20]*6)
        self.assertEqual(prices["pooled_tail"],140)
        self.assertEqual(prices["paired"]["full"],[56]*6)
        self.assertEqual(prices["anchors"]["D"]["wall1"],199)

    def test_invalid_calibration(self):
        s=score()
        s["evidence"]="EMULATOR"
        with self.assertRaises(ValueError):
            h.quote(s)
        s=score()
        s["details"]["C"]["cases"][-1]["charged"]-=1
        with self.assertRaises(ValueError):
            h.quote(s)
        s=score()
        stamp=s["details"]["D"]["cases"][1]["slabs"][0]["stamp"]
        stamp["pi1"]=stamp["sp1"]+1
        with self.assertRaises(ValueError):
            h.quote(s)

    def test_exact_scope(self):
        self.assertTrue(h.affected("service","l00.qkv.weight",1))
        self.assertFalse(h.affected("service","l00.qkv.weight",0))
        self.assertFalse(h.affected("service","l01.qkv.weight",1))
        self.assertFalse(h.affected("anchor","l00.qkv.weight",1))
        self.assertTrue(h.affected("qkv","l20.qkv.weight",0))

    def test_paired_signs(self):
        summary=h.grouped([("p",100),("q",-50),("r",0)])
        self.assertEqual([summary[k] for k in ("wins","losses","ties")],[1,1,1])
        self.assertEqual(summary["worst"],"q")
        self.assertEqual(summary["best"],"p")


if __name__=="__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.102
