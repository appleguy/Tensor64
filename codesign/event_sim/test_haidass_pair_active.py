"""Synthetic two-site HRA timing, trigger and coverage tests."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from . import haidass_pair_active as replay
from . import haidass_pair_active_price as price


def sample(i):
    site,rep=divmod(i,28)
    arm=price.ORDER[rep]
    active=arm.isupper()
    n=2 if arm.lower()=="c" else 1
    def clock(t):
        return (2**32-50+i+t) % 2**32
    def command(j):
        start=6+50*j
        stop=start+44
        return dict(id=i,i=j,imem=1816 if n==2 else 2320,before=1,after=3,
                    setup0=clock(start),setup1=clock(start+4),sp0=clock(start+6),
                    issued=clock(start+7),sp_prev=clock(stop-1),sp1=clock(stop),
                    end=clock(stop+1),wall=45,setup=4,submit=1,wait=37,poll_width=1,total=38)
    done=32 if active else 3
    wall=n*50+2+int(active)
    check=dict(id=i,ok=1,words=1792,act_bad=0,out_bad=0,guard_bad=0,carrier_bad=0,
               panel_bad=0,imem_bad=0,pi_bad=0)
    io=dict(id=i,first=int(active),at_sp=int(active),idle=0,
            wr_len=price.MAPS[site]["pi_bytes"]-1 if active else 0)
    return dict(id=i,site=site,warmup=rep<4,arm=arm,active=active,commands=n,
                cmds=[command(j) for j in range(n)],wall0=clock(0),wall1=clock(wall),wall=wall,
                len0=clock(2),len1=clock(3),pi_prev=clock(done-int(active)),pi1=clock(done),
                pi=done if active else 0,pi_poll_width=int(active),tail=0,work=n*50-6,
                check=check,io=io)


def fixture():
    profiles=[dict(id=i,mode="image_c",ok=1,boot=11,restored=11,data=0xf0028,
                   fast_on=0x5b060000,fast_end=0x5b060000,fast_off=0x5b000000,window=1000)
              for i in range(56)]
    x=dict(plan=price.PLAN,maps=price.MAPS,terminal=price.TERMINAL,units="Count",
           boot=dict(build="hra28r1",memory=8388608,schema=1,cases=56),mode="image_c",
           image=dict(ok=1,boot=11,tuned=0xf0028,mode="image_c"),timing_usable=True,
           warmup_ids=[i for i in range(56) if i%28<4],measured_ids=[i for i in range(56) if i%28>=4],
           cases=[sample(i) for i in range(56)],profiles=profiles)
    return dict(evidence="physical-capture",action="capture",status="complete",phase="done",
                readback_verified=True,sram_before="x",sram_after="x",target=price.TARGET,
                rom_zhash=price.PIN,rom_bytes=737280,terminal=price.TERMINAL,
                firmware="synthetic",revision="test",result=x)


class ActiveReceipt(unittest.TestCase):
    def test_wrapping_count_and_balanced_pairs(self):
        s=price.score(fixture())
        self.assertEqual(s["metrics"]["pi_clear_first"],28)
        self.assertEqual(s["metrics"]["retained"],48)
        for site in s["sites"]:
            self.assertEqual(site["arms"]["C"]["median"]["handoff"],6)
            self.assertEqual(site["paired"]["CD"]["median"]["wall"],50)
            self.assertEqual(len(site["paired"]["CD"]["pairs"]),6)
            self.assertEqual(site["paired"]["Dd"]["median"]["wall"],1)
        rate=replay.quote(s)[0]
        self.assertEqual((rate["D"]["launch"],rate["D"]["wire"],rate["D"]["run"]),(6,26,47))
        self.assertEqual(rate["D"]["wall"],53)
        self.assertEqual(rate["active_debit"],1)

    def test_endpoints_trigger_and_readback(self):
        for target,key in (("io","at_sp"),("io","wr_len"),("check","out_bad"),("check","guard_bad")):
            row=sample(6)
            row[target][key]^=1
            with self.assertRaises(ValueError):price.decompose(row)
        for key in ("pi1","tail","work","wall"):
            row=sample(7)
            row[key]+=1
            with self.assertRaises(ValueError):price.decompose(row)
        row=sample(6)
        first,second=row["cmds"]
        first["end"]=second["setup0"]
        first["wall"]+=5
        with self.assertRaisesRegex(ValueError,"handoff"):price.decompose(row)
        for key in ("readback_verified","terminal","rom_zhash"):
            record=fixture()
            record[key]=False
            with self.assertRaises(ValueError):price.score(record)

    def test_joint_pi_tail(self):
        row=sample(7)
        cmd=row["cmds"][0]
        cmd["end"]+=1
        cmd["wall"]+=1
        row.update(pi=51,pi_prev=cmd["sp1"],pi1=cmd["end"]-1,tail=1)
        counts=price.decompose(row)
        self.assertEqual((counts["tail"],counts["after_join"]),(1,2))
        self.assertEqual(counts["issue"]+counts["work"]+counts["tail"]+counts["after_join"],row["wall"])


class ActiveCalendar(unittest.TestCase):
    def test_two_witnesses_and_inference_scope(self):
        for i,s in enumerate(price.MAPS):
            x=dict(pack=False,age=0,lead=79,size=s["pi_bytes"],group=2,
                   weight="l00.gate_up.weight",index=s["slab"],base=s["dram"],
                   out=s["out"],cart=s["original"],dest=s["dest"])
            classify=lambda **changes:replay.classify(dict(x,**changes),price.MAPS)
            self.assertEqual(classify(),(i,"direct"))
            self.assertTrue(replay.eligible(("down","wide")[i],classify()))
            for key in ("base","index","out","cart","dest"):
                shifted=classify(**{key:x[key]+1})
                self.assertEqual(shifted,(i,"group"))
                self.assertFalse(replay.eligible("switch",shifted))
            self.assertFalse(replay.eligible("group",classify(group=4)))
            self.assertTrue(replay.eligible("length",classify(group=4)))
            for kwargs in (dict(age=1),dict(lead=80),dict(pack=True),dict(size=512)):
                self.assertIsNone(classify(**kwargs))

    def test_only_restoring_c_leaves_rsp_unreserved(self):
        ref=dict(marks={"g0@x":NS(end=11),"launch":NS(start=11)},
                 costs={"g0@x":11,"g2@x":19,"launch":79,"wire":21})
        site=dict(match=(0,"direct"),launch="launch",wire="wire",pack=False,age=0)
        rates=[dict(D=dict(launch=55,wire=10,run=80,wall=135,setup=9,wait=70,tail=0))]
        h=NS(PRICES={"conversion":{"old":1700}})
        with patch.dict(vars(replay),H=h,RATES=rates,PREP=dict(d=600,c=3400)):
            prices,_,solo,_,cost=replay.actions("switch","c",ref,{"g2@x":site})
        self.assertEqual(prices["g0@x"],11+600)
        self.assertEqual(prices["g2@x"],80+1700)
        self.assertEqual(solo,{"g2@x":1700})
        self.assertEqual((cost["make_d"],cost["restore_c"]),(600,1700))

    def test_both_panel_changes(self):
        prep=dict(d=600,c=3400)
        self.assertEqual(replay.swap_charge(False,prep,1700),(600,1700))
        self.assertEqual(replay.swap_charge(True,prep,1700),(600,3400))


if __name__=="__main__":unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.136
