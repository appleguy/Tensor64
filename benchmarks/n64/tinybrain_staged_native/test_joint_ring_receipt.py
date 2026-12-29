"""Matched fresh-AUX LIST receipts with ascending routed batches."""
import re
import unittest

from joint_ring_receipt import session_lengths, validate
from test_joint_attention_receipt import sample as attention


def sample(tokens=(31928,21661,25,7), *, active):
    tag = "TBRW" if active else "TBRE"
    raw = attention(tokens,active=True).replace("TBJA,",tag+",").replace("tbja29",tag.lower()+"29")
    rows = [f"{tag},READY,aux=54425257",f"{tag},START,aux=54425257"]
    # Create enough synthetic time to pay twelve five-ms settles per phase.
    def add(r,fields,n):
        for key in fields.split():
            r = re.sub(","+key+r"=(\d+)",lambda m:f",{key}={int(m[1])+n}",r)
        return r
    for r in raw.splitlines():
        if ",JOINT," in r:
            i = int(r.split(",")[2][2:])
            h = 308 if i>1 else 0
            r = (f"{tag},JOINT,i={i},sd=0,early=0,ready=0,pi={h},overlap={max(h-1,0)},"
                 f"join={h},use={h},release={h},slot0={h//2},slot1={h//2}")
        elif ",IDS," in r:
            r = add(r,"total",3000000*len(tokens))
        elif ",i=0," not in r:
            if ",PHASE," in r:
                r = add(r,"ticks",3000000)
            if ",RAIL," in r:
                r = add(r,"select",3000000)
            if ",OP," in r and ",op=5," in r:
                r = add(r,"wall reader rail",3000000)
        rows.append(r)
    for i,(n,b,w) in enumerate([(3304,86560768,44),(784,20389888,4),
                               (1344,35291136,12),(448,11567104,0)][:len(tokens)],1):
        rows.insert(-3,f"{tag},RING,i={i},sessions=12,posted={n},ready={n},pi={n},use={n},"
                    f"release={n},bytes={b},ahead={27*(n//28) if active else 0},wraps={w},"
                    f"pi_pending={int(active)},setup=1000,publish=10000,wait=9,close=2812800,settle=2812500")
    return "\n".join(rows)


class TestRingReceipt(unittest.TestCase):
    def test_sessions(self):
        self.assertEqual(list(session_lengths({"used":[0b10110101,7],"pin":[0b10010000,1]})),[56,28,56])
        for tokens in ((1,), (3,7), (8,3,1), (3,8,6,7), (3,8,6,9)):
            for active in (False,True):
                raw = sample(tokens,active=active)
                r = validate(raw,active=active)
                self.assertEqual(len(r["phases"]),len(tokens)+1)
                for p in r["phases"][1:]:
                    self.assertEqual(p["joint"]["sd"],0)
                    self.assertEqual(p["ring"]["posted"],p["resident_expert"]["bypass"])
                with self.assertRaises(ValueError):
                    validate(raw,active=not active)

    def test_wrong_evidence(self):
        raw = sample(active=True)
        row = next(r for r in raw.splitlines() if ",RING,i=2," in r)
        for field in row.split(",")[2:]:
            key = field.split("=")[0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(raw.replace(row,row.replace(field,key+"=999999999")))
        for bad in (raw.replace(row+"\n",""),raw.replace(row,row+"\n"+row),
                    raw.replace("settle=2812500","settle=2812499"),
                    raw.replace("54425257","54425245"),raw.replace("START,","READY,"),
                    raw.replace(",sd=0,early=0,",",sd=28,early=26,",1),
                    raw.replace(",overlap=307,",",overlap=306,",1),
                    sample(active=False).replace("pi_pending=0","pi_pending=1").replace(
                        "TBRE","TBRW").replace("tbre29","tbrw29")):
            with self.assertRaises(ValueError):
                validate(bad)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
