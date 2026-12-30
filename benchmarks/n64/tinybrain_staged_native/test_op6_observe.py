"""Synthetic timestamps for ordinary b18 fanouts, including stop in prefill."""
import re
import unittest
import plan_observation as observe
from test_router_prefill import prep_wire


def op6_wire(tokens=(31928,21661,25,7)):
    name = "tinybrain-router-prep-make"
    raw = prep_wire(name, tokens)
    result = observe.validate(raw, fixture=name, rom_zhash=observe.ROUTER_PREP[name][0])
    rows = []
    for wave in result["waves"]:
        i = wave["phase"]
        if i not in (1, 2) or wave["layer"]:
            continue
        for w, e in enumerate(e for e, n in enumerate(wave["fanout"]) if n):
            src = next(i for i,k in enumerate(("bypass","fill","hit")) if wave[k] & 1<<e)
            t = 20*w
            row = dict.fromkeys(observe.OP6_FIELDS.split(), 0)
            row.update(i=i,e=e,w=w,src=src,release=t+1,begin=t+2,end=t+3,eligible=t+3,
                       enter=t+4,issue=t+10,status=1,poll=t+11,busy=1,idle=t+12,
                       ack=t+13,restore=t+14,ret=t+15,consume=t+16)
            if src != 2:
                row.update(s=1,seq=w,admit=t+1,tail=t+2,wait=t+5,seen=t+6,head=w,ready=t+9)
            rows.append("TBDS,OP6,"+",".join(f"{k}={v}" for k,v in row.items()))
        for prefix in (f"PHASE,i={i},ticks=", f"OP,i={i},op=6,wall=", "total="):
            raw = re.sub(prefix + r"(\d+)", lambda m: prefix+str(int(m[1])+30), raw, count=1)
    return raw.replace("TBDS,IDS,", "\n".join(rows)+"\nTBDS,IDS,")


def check(raw):
    return observe.validate(raw, fixture=observe.OP6_FIXTURE, rom_zhash=observe.OP6_ROM)


class Op6(unittest.TestCase):
    def test_through_stop(self):
        for tokens in ((7,), (12,1), (12,9,7), (12,9,8,7), (12,9,8,6)):
            result = check(op6_wire(tokens))
            self.assertEqual(len(result["op6"]), 14 if len(tokens)==1 else 18)

    def test_malformed(self):
        raw = op6_wire()
        for a,b in (("src=1,release=", "src=2,release="), ("w=0,src=", "w=1,src="),
                    ("restore=14,ret=15", "restore=16,ret=15"), ("seen=6,", "seen=11,"),
                    ("seq=1,page=", "seq=0,page="), ("eligible=3,", "eligible=4,"),
                    ("TBDS,OP6,", "TBDS,NOTOP6,"), ("status=1,poll", "status=5,poll")):
            with self.subTest(a=a), self.assertRaises(ValueError):
                check(raw.replace(a,b,1))
        with self.assertRaises(ValueError):
            observe.validate(raw,fixture=observe.OP6_FIXTURE,rom_zhash="unbound")
