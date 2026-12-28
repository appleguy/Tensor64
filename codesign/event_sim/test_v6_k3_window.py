"""A measured local interval may replace a modeled one, never both add."""
from unittest import TestCase

from . import v6_k3_window as k
from . import v6_projection as p
from .test_v6_projection import fixture
from .v6_k3_calendar import propagation
from .v6_resource_trace import validate


def observation():
    geometry={key:dict(src=0x10000000+a, dst=d, bytes=b) for key,_,_,a,b,d in k.GEOMETRY}
    cases=[]
    for i,arm in enumerate("cpllpcpcllcp"):
        low = arm=="l"
        # Four different mock deltas. The first group is excluded.
        saving = (80,10,11,12)[i//3] if low else 0
        total = 210+i//3*20-saving
        spans=dict(k3_issue=(1,3),k2=(4,14),k3_join=(15,20),k3_clear=(20,23),k3=(24,39),
                   v1h_issue=(40,42),v_first=(43,78),seam=(79,80),exit=(total-2,total))
        if low:
            spans.update(v1h_join=(80,81),v1h_clear=(81,82),v1l_issue=(83,85),v_last=(86,111),
                         v1l_join=(112,113),v1l_clear=(113,114))
        else:
            spans.update(v_last=(81,105),v1h_join=(106,107),v1h_clear=(107,108),v1l_issue=(109,111),
                         v1l_join=(112,121),v1l_clear=(121,122))
        pi=dict(k3=dict(busy=True),v1h=dict(busy=False),v1l=dict(busy=not low))
        cases.append(dict(id=i,arm=arm,hit=low,fallback=False,warmup=i<3,spans=spans,pi=pi,
                          counts=dict(total=total)))
    return dict(evidence="MEASURED-PHYS",target="v6-k3-color",rom_zhash=k.ROM,hz=46875000,
                geometry=geometry,cases=cases,terminal="V6KC,END,mode=image_c,cases=12,errors=0,restored=1")


def calibration():
    cal=fixture()
    return dict(cal,decode_value=dict(mode="stripe32",clock=cal["clocks"]["v"]))


def model(layer, mode, *, slots=4, lift=True, long_first=True, landed=True, block_wire=False):
    cal=calibration()
    if mode:
        cal=k.install(cal,observation(),mode)
    host=dict(norm=15,rope_and_kv=7,router=33,residual_norm=20)
    mark=p.landing_part(layer,p.mapping(),"v") if landed else None
    return p.projection(cal,layer,lambda size:(2,round(size/1600),2),1,1,[7,6,4],host,
                        slots=slots,lift=lift,emit=True,long_first=long_first,
                        landing=mark,block_wire=block_wire)


class Window(TestCase):
    def test_joint_pair_and_exclusive_resources(self):
        for layer in (3,6,9):
            for lift in (False,True):
                base,c,l=(model(layer,mode,lift=lift) for mode in (None,"control","low"))
                self.assertEqual(c["count"]-l["count"],11)
                for t in (c,l):
                    self.assertEqual(t["stats"]["joint_kv"],1)
                    self.assertGreater(t["wall"]["body_other"],0)
                    self.assertEqual(t["count"],sum(t["wall"].values()))
                    for key in ("landed_bytes","pi_bytes","pi_reads","attn4_calls","attn8_calls"):
                        self.assertEqual(t["stats"][key],base["stats"][key])
                    validate(dict(t,ticks=t["count"]))
        pick=k.install(calibration(),observation(),"low")["decode_value"]["joint"]
        self.assertEqual(pick["ids"],[7,8])

    def test_other_windows_retain_original_clock(self):
        for layer,params in ((1,{}),(4,{}),(7,{}),(10,{}),(3,dict(slots=2)),
                             (3,dict(landed=False)),(3,dict(long_first=False)),(3,dict(block_wire=True))):
            self.assertEqual(model(layer,"low",**params),model(layer,None,**params))

    def test_reject_wrong_geometry_or_arithmetic(self):
        obs=observation()
        obs["geometry"]["v1l"]["dst"]+=8
        with self.assertRaises(ValueError):
            k.install(calibration(),obs,"low")
        for cal in (fixture("rsp"),dict(calibration(),scale="w"),fixture("a12"),fixture()):
            with self.assertRaises(ValueError):
                k.install(cal,observation(),"control")

    def test_sd_debit_is_in_net_wall(self):
        row=["b01",1,34,550,550,575,0,123,234]
        other=["b01",1,34,543,543,575,3,123,234]
        self.assertEqual(propagation([row],[other],10,1)["worst_position_count"],7)
        with self.assertRaises(ValueError):
            propagation([row],[other],10,2)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.204
