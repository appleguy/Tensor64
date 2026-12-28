"""Check the complete transferred calendar from a synthetic validated V6QO trace."""
import json
from unittest import TestCase
from scripts.test_v6_qkv_owned import TARGET, receipt, runner
from . import v6_projection as p, v6_owned_window as w
from .v6_qkv_boundary import aligned
from .v6_qkv_price import owned_panel
from .v6_resource_limits import preissue
from .v6_resource_trace import validate
from .v6_owned_calendar import propagation
from .test_v6_projection import fixture


def request(align=True, mode="r"):
    # The common decoder fixture exercises late joins. This transfer is only
    # for the observed grouped case in which each first status was idle.
    wire=receipt().replace(b",status=1,", b",status=8,")
    obs = dict(owned_panel(runner.logs.verify(TARGET, wire)), hz=46875000,
               target=TARGET, rom_zhash=p.PINS[TARGET], evidence="MEASURED-PHYS")
    cal=fixture()
    cal["clocks"]["q2b10"]["idle"]+=29
    cal["clocks"]["k10b1"]["idle"]+=41
    cal.update(long_first=True,decode_value=dict(mode="scheduled",clock=cal["clocks"]["v"]))
    if align:
        cal.update(placement=p.plan(p.addresses(dict(origins=aligned(relocate_l0=True)))))
    return json.loads(json.dumps(w.install(cal,obs,mode)))


def play(cal,i,lift=False,slots=4,emit=True):
    loc=p.landing_part(i,p.addresses(cal["placement"]),"v") if i else None
    result=p.projection(cal,i,lambda size:(2,size//200,2),1,1,[4,5,7],
        dict(norm=15,rope_and_kv=7,router=33,residual_norm=20),
        slots=slots,lift=lift,emit=emit,landing=loc)
    validate(dict(result,ticks=result["count"]))
    return result


class Windows(TestCase):
    def test_early_poll_is_paid_and_different_expert_work_rejected(self):
        old=dict(rows=[["b01",1,34,93750,0,0,0,17,11]],wall_ms={"qkv":2.0})
        new=dict(rows=[["b01",1,34,46875,0,0,3125,17,11]],
                 wall_ms={"qkv":43750/46875,"early_wait":3125/46875})
        cost=propagation(old,new)
        self.assertEqual(cost["saved_ms"],1)
        self.assertAlmostEqual(cost["lost_to_wait_ms"],1/15)
        new["rows"][0][-1]+=1
        with self.assertRaisesRegex(ValueError,"expert"):
            propagation(old,new)

    def test_map_and_chain(self):
        cal=request()
        self.assertEqual(cal["owned"]["match"],[True]*12)
        self.assertEqual([i for i,ok in enumerate(request(False)["owned"]["match"]) if ok],[3,6,9])
        for i in range(12):
            for lift in (False,True) if i else (False,):
                r=play(cal,i,lift)
                stats=r["stats"]
                self.assertEqual(stats["owned_windows"],1)
                self.assertEqual((stats["attn4_calls"],stats["attn8_calls"]),(28,4))
                self.assertEqual(stats["pi_bytes"]+stats["landed_bytes"]+p.Q4*lift,p.LAYER)
                self.assertEqual(stats["pi_reads"]+lift+bool(i),
                                 sum(len(x[2]) for x in p.parts(i,p.addresses(cal["placement"]))))
                self.assertEqual(play(cal,i,lift,emit=False)["count"],r["count"])
                self.assertEqual(sum(r["wall"].values()),r["count"])
                self.assertEqual(r["wall"]["weight_tags"],20*(3-int(lift))+(0 if i else 50))
                self.assertEqual(len([l for a,b,lanes,l in r["spans"] if "scale mask" in l]),int(i in (2,10)))

    def test_unmatched_control_and_full_tag_fee(self):
        self.assertEqual(play(request(),3,slots=2)["stats"]["owned_windows"],0)
        reduced,full=play(request(),0),play(request(mode="f"),0)
        self.assertEqual(full["wall"]["weight_tags"]-reduced["wall"]["weight_tags"],130+9*20)
        self.assertEqual((full["stats"]["pi_bytes"],full["stats"]["pi_reads"]),
                         (reduced["stats"]["pi_bytes"],reduced["stats"]["pi_reads"]))

    def test_before_lift_and_ownership(self):
        cal=request()
        args=(1,"auto",dict(launch=5,join=6,slope=0.5,after_length=0),{},cal,20)
        threshold=31+p.Q4//2
        self.assertEqual(preissue(dict(layer=0,terminal_window=threshold-1),*args),("none",0))
        self.assertEqual(preissue(dict(layer=0,terminal_window=threshold),*args),("terminal",31))
        with self.assertRaisesRegex(ValueError,"wrong input"):
            p.projection(cal,3,lambda n:None,1,1,[1]*3,{},slots=4,landing=("v",0,0,p.V8))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.227
