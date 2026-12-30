"""Standalone matched CPU and certified RSP b18 receipt fixtures."""
import re
import unittest

import plan_observation as observe
from test_plan_observation import sample, early_wire, signed_wire


def wire(active, tokens=(31928,21661,25,7)):
    text = signed_wire(early_wire(sample(tokens))).replace(
        "TBDS,SESSION_EDGE,", "TBDS,QUEUE,active=4,mask=15,peak=4\nTBDS,SESSION_EDGE,", 1)
    # Give prefill the same synthetic extra 200 Count ticks in both arms.
    text = text.replace("i=1,ticks=3000100,", "i=1,ticks=3000300,").replace(
        "i=1,op=4,wall=1,", "i=1,op=4,wall=201,")
    text = re.sub(r",total=(\d+)\nTBDS,STATE", lambda m: f",total={int(m[1])+200}\nTBDS,STATE",text)
    rows = []
    for layer, fan in re.findall(r"TBDS,WAVE,i=1,l=(\d+),.*?,fan=(\w+)",text):
        n = 1 if layer=="11" else 23
        attempt = int(active and n>1)
        counts = [int(x,36) for x in fan]
        encoded = []
        for t in range(n):
            rank = sorted(range(24), key=lambda e: -counts[e])[:4]
            code = (2 if t else 1) if attempt else 0
            for e in rank:
                assert counts[e]>0
                counts[e]-=1
                code = code*32+e
            encoded.append(f"{code:06x}")
        ok = attempt*(n-1)
        rows += [f"TBDS,RT,l={layer},mode={int(active)},n={n},pack={attempt},cert={attempt},"
                 f"rsp={2*attempt},rescore={attempt},cpu=1,accept={ok},reject={attempt},"
                 f"full={n-ok},loads={attempt},load_ticks={attempt},close={attempt}",
                 f"TBDS,RID,l={layer},ids={''.join(encoded)}"]
    return text.replace("TBDS,IDS,", "\n".join(rows)+"\nTBDS,IDS,")


class TestRouter(unittest.TestCase):
    def test_valid(self):
        for name,(pin,active) in observe.ROUTER_PREFILL.items():
            for ids in ((7,), (12,1), (12,9,7), (12,9,8,7), (12,9,8,6)):
                result = observe.validate(wire(active,ids),fixture=name,rom_zhash=pin)
                rows = result["router_prefill"]
                self.assertEqual(sum(r["n"] for r in rows),254)
                self.assertEqual(sum(r["accept"] for r in rows),active*242)
                self.assertEqual(rows[-1]["full"],1)

    def test_reject(self):
        name = "tinybrain-router-prefill-active"
        pin,_ = observe.ROUTER_PREFILL[name]
        text = wire(True)
        for bad in (wire(False),text.replace("load_ticks=1","load_ticks=3",1),
                    text.replace("accept=22","accept=23",1),text.replace("cpu=1,","cpu=201,",1),
                    re.sub(r"(RID,l=0,ids=)......",r"\g<1>100000",text),
                    re.sub(r"(RID,l=0,ids=)......",r"\g<1>1b5ab7",text),
                    text.replace("RID,l=0","RID,l=1",1),
                    text.replace("l=11,mode=1,n=1,pack=0","l=11,mode=1,n=1,pack=1")):
            with self.assertRaises(ValueError):
                observe.validate(bad,fixture=name,rom_zhash=pin)
        with self.assertRaises(ValueError):
            observe.validate(text,fixture="tinybrain-router-prefill-control",rom_zhash=pin)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
