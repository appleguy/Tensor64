"""Exercise CPU observation edges with a synthetic whole-session wire."""
from base64 import b64encode
from struct import pack
import unittest

import whole_v6_events_receipt as events
from test_whole_v6_cost_receipt import sample as cost_sample


def sample(rows=None):
    lines = [line for line in cost_sample().splitlines()
             if not line.startswith(("TBDS,COST,", "TBDS,CLOCK,"))]
    result = events._join(lines,17,lambda body: events._split(body,True,events.EVENT_ROM,early_pi=True),
                          (692,581),dict.fromkeys(range(12),(28,24)))
    phase = result["phases"][2]
    out = bytearray()

    def emit(kind, arg=0, value=0, t=0):
        out.extend(pack(">III", start+t, value, job<<16 | kind<<8 | arg))

    start = job = 0
    emit(1,3)
    cold = phase["sd_calls"]
    hot = phase["calls"] - cold
    for job in range(1,phase["calls"]+1):
        start = 100*job
        staged = job<=cold
        count, total, rank = ((cold,phase["sd_bytes"],job) if staged else
                              (hot,phase["pi_bytes"]-phase["sd_bytes"],job-cold))
        size, extra = divmod(total//512,count)
        size += rank<=extra
        emit(13,7 if staged else 3,0x80010000)
        if staged:
            emit(3,size,16136448)
            emit(4,(job-1)%64,1,1)
            emit(5,(job-1)%64,job-1,2)
            emit(15,1,2)
        emit(2,7 if staged else 3,0,3)
        emit(6,size,16136448,4)
        emit(12,0,0x12000800,4)
        emit(7,0,1,5)
        emit(8,0,0,6)
        emit(9,0,0,7)
        emit(10,0,0x8049c540,8)
        emit(17,0,16,9)
        emit(18,1,1,10)
        emit(16,0,0,11)
        emit(20,1,2,12)
        emit(22,0,3,14)
        emit(11,0,0,17)
        for op in range(1 if staged else 3,7):
            emit(14,op,(op-1)<<16,18)
    if rows is not None:
        # Retain the full synthetic job chain and add in-window operator observations.
        out.extend(pack(">III",start+18,0,1<<8) * (rows - len(out)//12))
    chunks = [f"TBDS,EV,n={i//12},d={b64encode(out[i:i+288]).decode()}" for i in range(0,len(out),288)]
    chunks.append(f"TBDS,EVMETA,i=2,hz=46875000,rows={len(out)//12},drop=0,wrap=1,base=4294967290,ticks={phase['ticks']}")
    i = next(i for i,line in enumerate(lines) if line.startswith("TBDS,IDS,"))
    return "\n".join(lines[:i]+chunks+lines[i:])+"\n"


class Events(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wire=sample()

    def test_rollover_and_high_address(self):
        result=events.validate(self.wire,rom_zhash=events.EVENT_ROM)
        self.assertEqual(result["events"]["jobs"],result["phases"][2]["calls"])
        rows=list(events.iter_events(self.wire))
        self.assertEqual(next(r["value"] for r in rows if r["kind"]==10),0x8049c540)
        self.assertLessEqual(max(map(len,self.wire.splitlines())),408)

    def test_full_capture_and_next_row(self):
        wire = sample(131072)
        self.assertLess(len(wire.encode()), 4 * 1024 * 1024)
        self.assertLessEqual(max(map(len,wire.splitlines())),408)
        self.assertEqual(events.validate(wire,rom_zhash=events.EVENT_ROM)["events"]["rows"],131072)
        with self.assertRaisesRegex(ValueError,"capacity"):
            for _ in events.iter_events(sample(131073)):
                pass

    def test_reject_drops_and_discontinuity(self):
        for a,b in (("drop=0","drop=1"),("wrap=1","wrap=0"),("EV,n=24,","EV,n=25,"),
                    ("EVMETA,","NOTMETA,"),("EV,n=0,d=","EV,n=0,d=!")):
            with self.subTest(a=a),self.assertRaises(ValueError):
                events.validate(self.wire.replace(a,b,1),rom_zhash=events.EVENT_ROM)
        with self.assertRaises(ValueError):
            events.validate(self.wire,rom_zhash="old")

    def test_q6d_pair(self):
        from test_plan_observation import signed_wire
        signed = signed_wire(self.wire)
        for fixture, wire, other in ((events.Q6D_EVENTS, signed, self.wire),
                                     (events.Q6D_CONTROL_EVENTS, self.wire, signed)):
            pin = events.IMAGE_PROFILES[fixture][0]
            result = events.validate(wire, fixture=fixture, rom_zhash=pin)
            self.assertEqual(result["events"]["jobs"], result["phases"][2]["calls"])
            with self.assertRaisesRegex(ValueError, "IMEM"):
                events.validate(other, fixture=fixture, rom_zhash=pin)
            with self.assertRaises(ValueError):
                events.validate(wire, fixture=fixture, rom_zhash=events.EVENT_ROM)

    def test_missing_and_late_ready(self):
        result=events.validate(self.wire,rom_zhash=events.EVENT_ROM)
        rows=list(events.iter_events(self.wire))
        edge=next(e for e in rows if e["kind"]==5)
        for k,v in (("tick",300),("job",0),("kind",8)):
            with self.subTest(k=k),self.assertRaises(ValueError):
                events.check(({**e,k:v} if e is edge else e for e in rows),
                             result["events"],result["phases"][2])

class QueueEvents(unittest.TestCase):
    def test_adopted_attention(self):
        rows = []
        for layer in range(12):
            def emit(kind, i, arg=0, value=0):
                rows.append(dict(job=1+layer*12+i, kind=kind, arg=arg,
                                 tick=len(rows), value=value))

            emit(13, 0, 4)
            for role, n in enumerate((12, 4, 4, 12)):
                for i in range(n):
                    emit(2, i, 4, layer << 24 | role << 16 | i)
                    if role == i == 0:
                        emit(6, i, 56)
                        emit(12, i)
                        emit(14, i, 3)
                    for k in (7, 8, 9):
                        emit(k, i)
                    emit(14, i, 4)
                    if i+1 < n:
                        emit(6, i+1, 102 if role == 2 else 56)
                        emit(12, i+1)
                        emit(14, i+1, 3)
                    emit(10, i, i%2)
                    if i+1 == n and role < 3:
                        emit(6, i, 102 if role == 1 else 56)
                        emit(12, i)
                    emit(11, i, i%2, i)
                    emit(14, i, 5)
                    emit(14, i, 6)

        adopted = set()
        logical = list(events._attention_handoffs(rows, 384, adopted))
        self.assertEqual(len(adopted), 36)
        for kind in (2, 6, 7, 8, 9, 10, 11, 12):
            self.assertEqual(sorted(e["job"] for e in logical if e["kind"] == kind),
                             list(range(1,385)))
        k = next(i for i,e in enumerate(rows) if e["kind"] == 2 and e["value"] == 65536)
        self.assertEqual(rows[k-5]["job"], 12)
        self.assertEqual(logical[k-5]["job"], logical[k]["job"])
        for bad in (rows[:k]+rows[k+1:], rows[:k]+rows[k-1:], rows[:k-4]+rows[k-5:],
                    rows[:k]+[dict(rows[k],value=0)]+rows[k+1:],
                    rows[:k-5]+[dict(rows[k-5],job=1)]+rows[k-4:],
                    rows[:k-5]+[dict(rows[k-5],tick=0)]+rows[k-4:]):
            with self.assertRaisesRegex(ValueError, "attention"):
                list(events._attention_handoffs(bad, 384, set()))

    def test_suffix_identity_and_ready_nesting(self):
        packets = []
        def edge(job,kind,tick,arg=0,value=0):
            packets.append(dict(job=job,kind=kind,tick=tick,arg=arg,value=value))
        edge(0,1,0)
        edge(1,23,0,1,1<<16 | 16)
        edge(1,13,1,7,0x80010000)
        for i in range(12):
            t=10+i*20
            edge(i+1,3,t,37,16136448+i*37)
            edge(i+1,4,t+1,i,8)
            edge(i+1,5,t+4,i,i)
            edge(i+1,15,t+1,1,3)
            edge(i+1,24,t,16 if i==1 else i+16,5)
            edge(i+1,2,t+5,7,1<<16 | (16+i))
            edge(i+1,6,t+6,37,16136448+i*37)
            edge(i+1,12,t+6,0,0x12000800)
            edge(i+1,7,t+7,0,1)
            edge(i+1,8,t+8)
            edge(i+1,9,t+9)
            edge(i+1,10,t+10)
            edge(i+1,11,t+11)
            for k in range(1,7):
                edge(i+1,14,t+12,k)
        phase=dict(ticks=300,calls=12,sd_calls=12,pi_bytes=12*37*512,sd_bytes=12*37*512,
                   resident_expert=dict(used=[2],hit=[2],prefix=[2]),
                   ring=dict(posted=12,wait=60),rpi=dict(ready_before_use=5))
        meta=dict(i=2,hz=46875000,base=0,ticks=300,wrap=0,drop=0,rows=len(packets))
        self.assertEqual(events.check(packets,meta,phase,depth=8)["counts"]["ready_call"],12)
        for depth in (None,4):
            with self.assertRaises(ValueError):
                events.check(packets,meta,phase,depth=depth)
        for k,field,value in [(2,"value",0),(15,"value",6),(24,"arg",0),(23,"arg",0),
                              (24,"value",6),(24,"kind",16)]:
            row=next(r for r in packets if r["kind"]==k)
            old=row[field]
            row[field]=value
            with self.assertRaises(ValueError):
                events.check(packets,meta,phase,depth=8)
            row[field]=old


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
