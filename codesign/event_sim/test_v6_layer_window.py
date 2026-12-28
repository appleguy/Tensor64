"""Calibrate the ordered projection from joined Q0/V0 through the final O."""
from unittest import TestCase
from scripts.test_v6_qkv_layer import TARGET, receipt, runner
from . import v6_projection as p, v6_layer_window as w
from .test_v6_owned_window import request
from .v6_layer_price import layer
from .v6_resource_trace import validate
from .test_v6_concurrent_price import capture as concurrent_capture
from .test_v6_context_price import capture as context_capture
from .v6_stream_price import score


def fixture(mode="r", sensitivity="point", aligned=True):
    raw=receipt(early=True).replace(b",status=1,",b",status=8,")
    obs=dict(layer(runner.logs.verify(TARGET,raw)),hz=46875000,target=TARGET,
             rom_zhash=p.PINS[TARGET],evidence="MEASURED-PHYS")
    cal=request(aligned)
    del cal["owned"]
    cal["kv_clock"]=dict(mode="t",reader="t",attention=[[50,120,80] for _ in range(128)],
                         insert=[[500+pos+int(i==0)*20 for i in range(12)] for pos in range(128)])
    return w.install(cal,obs,mode,sensitivity)


def play(cal,i=3,lift=False,pos=33,emit=True):
    loc=p.landing_part(i,p.addresses(cal["placement"]),"v") if i else None
    result=p.projection(cal,i,lambda n:(2,n//400,2),1,1,[1]*3,
            dict(norm=15,rope_and_kv=7,router=33,residual_norm=20),
            slots=4,lift=lift,emit=emit,landing=loc,start_pos=pos)
    validate(dict(result,ticks=result["count"]))
    return result


class LayerWindow(TestCase):
    def test_same_link_control_and_regular(self):
        ctx=score(context_capture(distribution=True))
        for group,base in (("q",100),("r",150)):
            for live,row in ctx["middle"][group].items():
                row["reader"]=base+int(live)+(20 if int(live)>64 else 0)
        control=w.context_curve(ctx,"qd-control")
        regular=w.context_curve(ctx,"qd-regular")
        self.assertEqual(regular[:4],[None,None,None,154])
        self.assertEqual(regular[63:65],[214,235])
        self.assertEqual(regular[127],298)
        self.assertTrue(all(y-x==50 for x,y in zip(control[3:],regular[3:])))
        with self.assertRaisesRegex(ValueError,"physical V6QD"):
            w.context_curve(score(context_capture()),"qd-control")
        with self.assertRaisesRegex(ValueError,"physical V6QX"):
            w.context_curve(ctx)
        panel=concurrent_capture()
        for row in panel["result"]["cases"][8:]:
            for poll in row["pi"][:24]:
                poll["status"]=8
        obs=score(panel)
        cal=fixture()
        del cal["owned"]
        for arm in ("c","r"):
            q=w.install(cal,obs,arm,"qd-control",ctx)
            r=w.install(cal,obs,arm,"qd-regular",ctx)
            for pos in (3,33,63,64,72,127):
                a,b=play(q,pos=pos),play(r,pos=pos)
                self.assertEqual(b["count"]-a["count"],50)
                self.assertEqual(a["stats"]["pi_reads"],b["stats"]["pi_reads"])
                self.assertEqual(sum(b["wall"][k] for k in p.CLOCKS),regular[pos])
                self.assertEqual(b["count"],play(r,pos=pos,emit=False)["count"])

    def test_context_replaces_reader_only(self):
        ctx=score(context_capture())
        for live, row in ctx["middle"]["t"].items():
            t=int(live)
            row["reader"]=400+3*t+(50 if t>64 else 0)
        panel=concurrent_capture()
        for row in panel["result"]["cases"][8:]:
            for poll in row["pi"][:24]:
                poll["status"]=8
        obs=score(panel)
        cal=fixture()
        del cal["owned"]
        for arm in ("c","r"):
            clock=w.install(cal,obs,arm,"context",ctx)
            point=w.install(cal,obs,arm)
            for live in (4,31,33,34,48,63,64,65,66,87,127,128):
                r=play(clock,pos=live-1)
                origin=play(point,pos=live-1)
                y=400+3*live+(50 if live>64 else 0)
                self.assertEqual(sum(r["wall"][k] for k in p.CLOCKS),y)
                self.assertEqual(r["count"]-origin["count"],y-sum(origin["wall"][k] for k in p.CLOCKS))
                self.assertEqual(r["stats"]["pi_reads"],origin["stats"]["pi_reads"])
                self.assertEqual(r["count"],play(clock,pos=live-1,emit=False)["count"])
            with self.assertRaisesRegex(ValueError,"starts at live"):
                play(clock,pos=2)
            with self.assertRaisesRegex(ValueError,"physical V6QX"):
                w.install(cal,obs,arm,"context",dict(ctx,evidence="fallback"))

    def test_async_workers(self):
        case=concurrent_capture(origin=2**32-456000)
        for row in case["result"]["cases"][8:]:
            for poll in row["pi"][:24]:
                poll["status"]=8
        observed=score(case)
        cal=fixture()
        del cal["owned"]
        serial=w.install(cal,observed,"r")
        concurrent=w.install(cal,observed,"c")
        for i in range(12):
            s=play(serial,i)
            c=play(concurrent,i)
            self.assertEqual(c["wall"]["body_setup"]-s["wall"]["body_setup"],observed["ucode"]["total"])
            # Q0 may still be arriving during the upload at this entry.
            saved=s["wall"]["pi_exposed"]-c["wall"]["pi_exposed"]
            # L0 alone prepays V0, unlike the eleven W8 landings.
            prep=serial["owned"]["v"]-concurrent["owned"]["v"] if i==0 else 0
            self.assertEqual(c["count"]-s["count"],observed["ucode"]["total"]-saved-prep)
            self.assertEqual(play(concurrent,i,lift=True)["count"]-play(serial,i,lift=True)["count"],
                             observed["ucode"]["total"]-prep)
            self.assertEqual(c["stats"]["pi_bytes"],s["stats"]["pi_bytes"])
            self.assertEqual(c["stats"]["pi_reads"],s["stats"]["pi_reads"])
            self.assertEqual(sum(b-a for a,b,roles,label in c["spans"] if "rsp" in roles),
                             c["stats"]["qk_adjust"]+c["wall"]["attn4"])
            self.assertEqual(len([l for a,b,roles,l in c["spans"] if "reserved" in l]),16)
        with self.assertRaisesRegex(ValueError,"all-joined"):
            w.install(cal,score(concurrent_capture()),"c")

    def test_anchor_and_clock(self):
        for mode in ("r","f"):
            cal=fixture(mode)
            price=cal["owned"]["layer"]
            self.assertEqual(price["total"],44000)
            for i in range(12):
                for lift in (False,True) if i else (False,):
                    result=play(cal,i,lift)
                    stats=result["stats"]
                    self.assertEqual((stats["layer_windows"],stats["attn4_calls"],stats["attn8_calls"]),(1,28,4))
                    self.assertEqual(stats["pi_bytes"]+stats["landed_bytes"]+p.Q4*lift,p.LAYER)
                    self.assertEqual(stats["pi_reads"]+lift+bool(i),
                        sum(len(x[2]) for x in p.parts(i,p.addresses(cal["placement"]))))
                    self.assertEqual(result["count"],play(cal,i,lift,emit=False)["count"])
                    self.assertEqual(result["count"],sum(result["wall"].values()))
                    if i==3:
                        self.assertEqual(stats["output_recut"],0)
                        self.assertEqual(sum(result["wall"][k] for k in p.CLOCKS),200)
                        if lift:
                            self.assertEqual(result["count"],price["total"]+price["act"]+
                                price["const"]+cal["setup"]+15+33+20)

    def test_reader_costs_and_position(self):
        point,ratio=fixture(),fixture(sensitivity="ratio")
        for pos in (28,33,47,63,64,127):
            a,b=play(point,pos=pos),play(ratio,pos=pos)
            self.assertEqual(a["count"]-b["count"],50 if pos<64 and pos!=33 else 0)
            self.assertEqual(a["stats"]["pi_bytes"],b["stats"]["pi_bytes"])
        with self.assertRaisesRegex(ValueError,"unsupported QKV"):
            fixture(aligned=False)

    def test_output_fragments_cannot_publish_early(self):
        price=fixture()["owned"]["layer"]
        _,events=w.stream(price["cuts"],price,False,lambda n:(5,n//32,10))
        tags=[label for a,b,t,label,who in events if t=="weight_tags"]
        self.assertEqual(len(tags),2)
        for i in range(4,12):
            joins=[b for a,b,t,label,who in events if label.startswith(f"O{i} part ") and label.endswith(" join")]
            begin=next(a for a,b,t,label,who in events if label.startswith(f"O{i} ·"))
            self.assertEqual(len(joins),len(price["cuts"][i]))
            self.assertLessEqual(max(joins),begin)
        self.assertTrue(any(t=="pi_exposed" for a,b,t,label,who in events))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.247
