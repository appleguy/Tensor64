"""Exercise both cache policies with real receipt structure and made-up costs."""
import unittest

from joint_attention_receipt import validate as baseline
from joint_cache_receipt import validate
from test_joint_attention_receipt import sample as attention


def sample(tokens=(31928,21661,25,7), *, indexed, donor=None):
    raw = donor or attention(tokens,active=True)
    phases = baseline(raw,active=True)["phases"]
    tag = "TBCX" if indexed else "TBCK"
    rows = raw.replace("TBJA,",tag+",").replace("tbja29",tag.lower()+"29").splitlines()
    for phase in phases:
        i = phase["i"]
        n = 192+154 if i>1 else 0
        size = (144*28672+24*28672+24*52224+153*65536+45568) if i>1 else 0
        direct = phase["direct_calls"]
        packed = phase["direct_bytes"]
        for s,(calls,b) in enumerate(((direct-n,packed-size),(n,size),
                                     (phase["calls"]-direct, phase["pi_bytes"]-packed))):
            count = calls if indexed and s!=2 else 0
            ticks = phase["rail"]["cache"] if s==2 else 0
            rows.insert(-3,f"{tag},DCACHE,i={i},slot={s},calls={calls},bytes={b},indexed={count},ticks={ticks}")
    return "\n".join(rows)


class TestCache(unittest.TestCase):
    def test_stops_and_cap(self):
        for ids in ((7,), (4,1), (4,6,7), (4,6,5,7), (4,6,5,3)):
            for arm in (False,True):
                raw = sample(ids,indexed=arm)
                result = validate(raw,indexed=arm)
                self.assertEqual(len(result["phases"]),1+len(ids))
                with self.assertRaises(ValueError):
                    validate(raw,indexed=not arm)

    def test_misreported_cache(self):
        raw = sample(indexed=True)
        for old,new in (("indexed=346","indexed=0"),("slot=2","slot=1"),
                        ("bytes=16142848","bytes=16142336"),("indexed=0,ticks=1","indexed=1,ticks=1"),
                        ("indexed=0,ticks=1","indexed=0,ticks=2")):
            bad = raw.replace(old,new,1)
            self.assertNotEqual(raw,bad)
            with self.assertRaises(ValueError):
                validate(bad,indexed=True)
        with self.assertRaises(ValueError):
            validate(raw.replace("TBCX","TBCK").replace("tbcx29","tbck29"),indexed=False)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
