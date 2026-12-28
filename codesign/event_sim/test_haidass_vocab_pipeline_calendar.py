"""Synthetic HVP cases. Test calendars without reading a hardware receipt."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from . import haidass_vocab_pipeline_calendar as h
from . import haidass_vocab_issue as v


def timing(arm,index,clock=0):
    """One artificial complete record, useful even across Count wrap."""
    row = dict(id=index,arm=arm,warmup=index<2,wall0=clock,pi=[],bands=[],clear=31)
    now = 48
    def tick(t):
        return (clock+t)&h.MASK
    for i in range(9):
        entry = now+30
        w = dict(ready0=tick(now),ready1=tick(entry),ready=30,
                 submit=tick(entry+125),queued=tick(entry+955),flush=tick(entry+990))
        row["bands"].append(w)
        def fold(b,start):
            row["bands"][b].update(f0=tick(start),f1=tick(start+19750))
        if arm=="p" and i:
            fold(i-1,entry+1100)
        w.update(wait=tick(entry+(20950 if arm=="p" and i else 1090)),
                 done=tick(entry+67700),inv=tick(entry+69450))
        now = entry+69500
        if arm=="s" or i==8:
            fold(i,now)
            now += 19800
        events = ((90,26000),(26100,61800)) if i%2==0 else ((90,61250),)
        for start,end in events:
            row["pi"].append(dict(band=i+1,len1=tick(entry+start),issue=20,
                                  idle=tick(entry+end),busy_lo=tick(entry+end-100),saw_busy=True))
    row.update(tail=dict(ready0=tick(now),ready1=tick(now+30),ready=30),
               wall1=tick(now+61),wall=now+61)
    return row


def fixture():
    row = [timing(arm,j) for j,arm in enumerate("sppsspps")]
    cuts = []
    dest = [7284912,7350960,7417008,6962928,7028976,7095024,7161072,7227120,7293168,7359216]
    for i in range(1,10):
        offset = 0
        while offset<h.BAND:
            addr = 561760+i*h.BAND+offset
            size = min(h.BAND-offset,131072-addr%131072)
            cuts.append(dict(band=i,cart=addr,dest=dest[i]+offset,bytes=size))
            offset += size
    pairs = [dict(ids=[a,b],wall=row[a]["wall"]-row[b]["wall"]) for a,b in ((3,2),(4,5),(7,6))]
    return dict(cases=row,cuts=cuts,pairs=pairs)


class Pipeline(unittest.TestCase):
    def test_charge_complete_windows(self):
        s = h.profiles(timing("s",2))
        p = h.profiles(timing("p",3,h.MASK-50000))
        self.assertEqual(s["wall"]-p["wall"],8*19800)
        self.assertEqual(sum(w.fold>0 for w in p["waves"]),8)
        self.assertEqual(p["drain"],19800)
        self.assertEqual(p["probe"],100)

    def test_fold_accounting_uses_nested_clock_once(self):
        for arm in ("s","p"):
            row = timing(arm,2,h.MASK-40000)
            parts = h.measured_parts(row)
            self.assertEqual(parts["nested"],8*19750 if arm=="p" else 0)
            self.assertEqual(parts["w"]+parts["f_outside"]+parts["other"],row["wall"])

    def test_refuse_a_missing_interval(self):
        s = timing("s",2)
        s["wall"] += 7
        with self.assertRaisesRegex(ValueError,"wall partition"):
            h.profiles(s)

    def test_no_issue_during_submit_or_invalidate(self):
        w = h.profiles(timing("p",2))["waves"][1]
        self.assertGreaterEqual(h.poll(w,240,25,40),w.flush)
        self.assertGreaterEqual(h.poll(w,w.done+2,25,40),w.inv)
        self.assertGreaterEqual(h.poll(w,w.done-1,25,40),w.inv)
        self.assertGreaterEqual(h.poll(w,w.f0+2,25,40),w.f1)
        self.assertLess(h.poll(w,w.f0+2,25,40,True),w.f1)

    def test_wire_observations_transfer_only_to_matching_sizes(self):
        band = v.Piece(0,h.BAND,0,0,20,62000,0)
        partial = replace(band,size=32000)
        head = v.Head((band,)*15+(partial,),(),0,(),0,(),0,())
        bounds = [dict(size=h.BAND,lower=t,upper=t+60) for t in (61400,61500)]
        bounds.append(dict(size=32000,lower=0,upper=31000))
        low,counts = h.observed_wire(head,bounds,"lower",True)
        self.assertEqual((low.pieces[0].wire,low.pieces[14].wire),(62000,61450))
        self.assertEqual(low.pieces[-1],partial)
        self.assertEqual(counts["transferred"],1)
        high,counts = h.observed_wire(head,bounds,"upper",False)
        self.assertEqual(high.pieces[0].wire,61510)
        self.assertEqual(counts["transferred_full"],15)

    def test_fold_must_outlast_wait_to_extend_pipeline(self):
        p = h.profiles(timing("p",2))["waves"][1]
        s = h.profiles(timing("s",3))["waves"][1]
        self.assertEqual(p.adjust(100).end,p.end)
        self.assertGreater(p.adjust(300).end,p.end)
        self.assertEqual(s.adjust(100).end-s.end,s.fold)

    def test_rearm_third_wire_only_after_second(self):
        w = h.profiles(timing("p",2))["waves"][1]
        pi = [SimpleNamespace(wire=20000)]*3
        observed,service = h.service(w,pi,100,30)
        self.assertGreaterEqual(observed,w.wire+service+60)
        self.assertEqual(service,60000)

    def test_band_release_requires_the_final_score(self):
        head = SimpleNamespace(ring=0,bands=[(i*h.BAND,(i%7)*h.BAND,0) for i in range(8)])
        p = v.Piece(7*h.BAND,h.BAND,0,0,100,50000,2)
        with self.assertRaisesRegex(ValueError,"still live"):
            h.lease(head,{0},0,[p])
        with self.assertRaisesRegex(ValueError,"overwrote"):
            h.lease(head,{0},1,[p])
        live = {6}
        h.lease(head,live,5,[p])
        self.assertEqual(live,{6,7})

    def test_measured_front_is_counted_once(self):
        bands = tuple((i*131072,(i%7)*h.BAND,2*max(0,i-6)) for i in range(h.N))
        pieces = []
        for i,(cart,addr,release) in enumerate(bands[1:],1):
            parts = (16000,h.BAND-16000) if i<10 and i%2 else (h.BAND,)
            off = 0
            for n in parts:
                pieces.append(v.Piece(i*h.BAND+off,n,cart+off,addr+off,55,n,release))
                off += n
        head = SimpleNamespace(ring=0,bands=bands,pieces=pieces,sample=37500)
        for arm in ("s","p"):
            model = h.profiles(timing(arm,4))
            run = h.simulate(head,model,exact=True)
            self.assertEqual((run["commands"],run["folds"],run["anchor"]),(279,279,9))
            self.assertEqual(run["entry"],model["wall"])
            self.assertEqual(run["wires"],len(pieces)-14)
            extra = h.simulate(head,dict(model,wall=model["wall"]+101),exact=True)
            self.assertEqual(extra["wall"]-run["wall"],101)
            self.assertLessEqual(run["peak"],3*h.BAND)

    def test_third_prompt_piece_uses_a_split_template(self):
        for arm in ("s","p"):
            model = h.profiles(timing(arm,4))
            self.assertEqual(h.wave_for(model,57,3).width,2)
            self.assertEqual(h.wave_for(model,287,0).width,1)

    def test_final_wire_greater_than_censored_service(self):
        model = h.profiles(timing("p",2))
        wave = model["waves"][1]
        visible,_ = h.service(wave,[SimpleNamespace(wire=wave.end+100)],100,20)
        self.assertGreater(visible,wave.end)

    def test_complete_head_counts_and_one_final_drain(self):
        bands = tuple((i*131072,(i%7)*h.BAND,2*max(0,i-6)) for i in range(h.N))
        pieces = tuple(v.Piece(i*h.BAND,h.BAND,cart,addr,50,60000,release)
                       for i,(cart,addr,release) in enumerate(bands) if i)
        head = SimpleNamespace(ring=0,bands=bands,pieces=pieces,sample=37500)
        model = h.profiles(timing("p",3))
        run = h.simulate(head,model)
        self.assertEqual((run["commands"],run["folds"],run["wires"]),(288,288,287))
        self.assertEqual(run["drain"],19800)
        self.assertEqual(run["entry"]+run["cpu"]+run["ready"]+run["drain"]+
                         run["clear"]+run["late"]+run["sample"],run["wall"])
        self.assertGreater(h.simulate(head,model,wire_pct=130)["late"],run["late"])


if __name__=="__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.242
