"""Small synthetic HRP edge cases. The live scorer consumes its original receipt."""
import unittest
from codesign.event_sim import haidass_row_pair as r
from codesign.event_sim import haidass_row_pair_price as p


def fixture():
    def row(i):
        arm=p.ORDER[i]
        d=arm=="d"
        t=lambda x:((1<<32)-55+x+i)%(1<<32)
        def cmd(j,offset,kind,service):
            done=offset+10+service
            return dict(id=i,i=j,kind=kind,imem=(840,2320)[j] if d else 1816,
                        setup0=t(offset),setup1=t(offset+6),sp0=t(offset+8),issued=t(offset+10),
                        sp_prev=t(done-2),sp1=t(done),end=t(done+1),before=3,after=3,pi0=0,pi1=0,
                        setup=6,submit=2,wait=service,total=service+2,poll_width=2,wall=service+11)
        slow=100 if i<2 else 0
        if d:
            pack=25
            commands=[cmd(0,2,"p",9),cmd(1,28,"r",54+slow)]
        else:
            pack=45
            commands=[cmd(0,48,"r",30),cmd(1,91,"r",30+slow)]
        first=pack+3
        last=(93 if d else 132)+slow
        return dict(id=i,arm=arm,warmup=int(i<2),pack0=t(0),pack1=t(pack),first=t(first),last=t(last),
                    commands=2-int(d),charged=last,wall=last-first,reformat=pack,prelaunch=3,
                    cmds=commands,check=dict(id=i,words=1792,ok=1,act_bad=0,panel_bad=0,out_bad=0,
                    guard_bad=0,carrier_bad=0,imem_bad=0))
    prof=[dict(id=i,mode="image_c",ok=1,boot=1,data=0xf0028,restored=1,fast_on=0x5b060000,
               fast_end=0x5b060000,fast_off=0x5b000000,window=300) for i in range(14)]
    result=dict(mode="image_c",units="Count",terminal=p.TERMINAL,plan=dict(p.PLAN),timing_usable=True,
                boot=dict(build="hrp28r1",memory=8388608,schema=1,cases=14),
                image=dict(mode="image_c",boot=1,tuned=0xf0028,ok=1),profiles=prof,
                cases=[row(i) for i in range(14)],warmup_ids=[0,1],measured_ids=list(range(2,14)))
    return dict(target=p.TARGET,rom_zhash=p.PIN,rom_bytes=278528,terminal=p.TERMINAL,status="complete",
                phase="done",action="capture",evidence="physical-capture",readback_verified=True,
                sram_before="a",sram_after="a",firmware=[],revision={},result=result)


class Receipt(unittest.TestCase):
    def test_wrap_and_pairs(self):
        src=fixture()
        self.assertLess(src["result"]["cases"][2]["last"],src["result"]["cases"][2]["pack0"])
        scored=p.score(src)
        self.assertEqual([(z["c"],z["d"]) for z in scored["pairs"]],[(2,3),(5,4),(6,7),(9,8),(10,11),(13,12)])
        comp=scored["paired"]["median"]
        self.assertEqual((comp["charged"],comp["wall"],comp["once"]),(39,19,20))
        self.assertEqual(comp["handoff"],2)
        d=scored["arms"]["d"]["median"]
        self.assertEqual((d["reformat"],d["pack_wait"],d["wait"]),(25,9,54))

    def test_damaged_order_or_calibration(self):
        for key,bad in (("warmup",1),("arm","c"),("charged",94),("prelaunch",4)):
            src=fixture()
            src["result"]["cases"][3][key]=bad
            with self.assertRaises(ValueError):p.score(src)
        for key,bad in (("pi1",1),("after",7),("imem",900),("kind","r"),("sp_prev",300)):
            src=fixture()
            src["result"]["cases"][3]["cmds"][0][key]=bad
            with self.assertRaises(ValueError):p.score(src)

    def test_reject_wrong_probe_or_failed_readback(self):
        for key,bad in (("rom_zhash","other"),("status","fail"),("readback_verified",False)):
            raw=fixture()
            raw[key]=bad
            with self.assertRaises(ValueError):p.score(raw)
        for key in ("guard_bad","panel_bad","act_bad","carrier_bad","imem_bad","out_bad"):
            raw=fixture()
            raw["result"]["cases"][0]["check"][key]=1
            with self.assertRaises(ValueError):p.score(raw)

    def test_joint_price(self):
        measured=r.rates(p.score(fixture()))
        # Two full runs plus one paid preparation, with CPU charged at a deliberate PI join.
        self.assertEqual(r.bill("join_d",True,7,84,48,measured),(7,28,65))
        self.assertEqual(r.bill("join_d",False,0,84,0,measured),(0,0,65))
        self.assertEqual(r.bill("delta_d",True,7,84,48,measured),(0,28,65))
        self.assertEqual(r.bill("gates_d",False,7,84,0,measured),(0,0,65))
        self.assertEqual(r.bill("gates_c",True,0,84,48,measured),(0,48,84))

    def test_alternative_live_panels(self):
        for groups in (5,6):
            for mode in r.MODES:
                points=r.panel_map(groups,mode)
                if mode.endswith("_d"):
                    self.assertIn((4990320,4998768,2),points)
                    self.assertNotIn((4995184,4999280,2),points)
                else:self.assertEqual(len(points),groups)
        self.assertEqual(r.panel_map(5,"gates_d")[-1],(5021808,5025904,4))
        with self.assertRaises(ValueError):r.panel_map(6,"gates_d",4981871)

    def test_one_site_rebuild_and_repeated_service(self):
        self.assertTrue(r.policy("site_d",r.MATRIX,2,0))
        self.assertFalse(r.policy("site_d",r.MATRIX,2,1))
        self.assertFalse(r.policy("site_d",r.MATRIX,4,0))
        self.assertTrue(r.policy("matrix_d",r.MATRIX,2,13))
        self.assertFalse(r.policy("matrix_d","l01.gate_up.weight",2,13))
        one=dict(pairs=1,helpers=1)
        self.assertEqual(r.traffic("site_d",one)["cpu_read_delta"],0)
        full=r.traffic("gates_d",dict(pairs=14,helpers=1))
        self.assertEqual(full["sp_operand_delta"],14*(122560-180352)+16896)
        self.assertEqual(full["sp_requests_delta"],14*(281-400)+81)
        self.assertEqual(full["cpu_read_delta"],-8192)


if __name__=="__main__":unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.124
