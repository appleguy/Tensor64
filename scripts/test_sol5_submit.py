"""Offline SOL5 submit controls with a timer wrap, both directions and a loss."""
import unittest
from unittest.mock import patch

from scripts import test_q8_capture as transport
from codesign.event_sim.sol5_submit import compare, pair, score
import sol5_submit_log as decoder

runner = transport.runner


def sample():
    lines = ["SUBMIT,BOOT,build=sol5sub27,memory=8388608,overlay=0x10000000",decoder.PLAN]
    tick = 2**32-200
    for i in range(16):
        overlap = i%4 in (1,2)
        rows,live = (32 if i<8 else 224),(32 if i%8>=4 else 16)
        arm = "overlap" if overlap else "serial"
        lines.append(f"SUBMIT,CASE,id={i},rows={rows},live={live},arm={arm}")
        for rep in range(8):
            t = dict(id=i,rep=rep,start=tick)
            def stamp(name,delta):
                nonlocal tick
                tick = (tick+delta)&decoder.MASK
                t[name]=tick
            stamp("setup",28)
            stamp("submit",40)
            stamp("flush",50)
            for key in (("cpu","join") if overlap else ("join","cpu")):
                stamp(key+"_lo",2)
                if key=="join":
                    stamp("join_hi",100 if overlap else 600)
                else:
                    stamp("cpu_hi",400 if not overlap else 950 if rep==0 else 410)
            stamp("unpack",65)
            stamp("scale",39)
            stamp("end",15 if overlap else 10)
            lines.append("SUBMIT,TIME,"+",".join(f"{k}={t[k]}" for k in decoder.TIME.split()))
            tick = (tick+15)&decoder.MASK
        lines.append(f"SUBMIT,CHECK,id={i},dots={8*rows},scores={8*live},dot_bad=0,"
                     "scale_bad=0,score_bad=0,guards=0,ok=1")
    return ("\n".join([*lines,decoder.END])+"\n").encode()


def decode(raw):
    return runner.logs.verify("sol5-submit",raw)


class SubmitTest(unittest.TestCase):
    def test_pair_prices_elapsed_and_cpu_tax(self):
        result = decode(sample())
        self.assertFalse(result["timing_usable"])
        raw = result["cases"]
        self.assertEqual(len(raw),16)
        self.assertGreater(raw[0]["samples"][0]["start"],raw[0]["samples"][0]["end"])
        pairs = [pair(a,b) for a,b in zip(raw[0]["samples"],raw[1]["samples"],strict=True)]
        stats = compare(pairs)
        self.assertEqual(stats["wins"],7)
        self.assertEqual(stats["losses"],1)
        self.assertEqual(stats["join_reduction"]["mean"],500)
        self.assertEqual(stats["net"]["median"],485)
        self.assertEqual(stats["net"]["min"],-55)
        self.assertEqual(stats["other_tax"]["mean"],5)
        self.assertEqual(stats["cpu_tax"]["median"],10)
        self.assertEqual(sum(c["check"]["dots"] for c in raw),16384)
        self.assertEqual(sum(c["check"]["scores"] for c in raw),3072)
        with self.assertRaises(ValueError):
            score(dict(evidence="offline-replay",result=result))

    def test_reject_errors_and_swapped_arms(self):
        raw = sample()
        for before,after in ((b"guards=0",b"guards=1"),(b"dot_bad=0",b"dot_bad=1"),
                             (b"score_bad=0",b"score_bad=1"),(b"scale_bad=0",b"scale_bad=1"),
                             (b"arm=serial",b"arm=overlap"),(b"rep=1",b"rep=2"),
                             (b"scores=128",b"scores=0"),(b"overlay=0x1",b"overlay=0x0"),
                             (b"submit=",b"setup="),(b"live=16",b"live=32"),
                             (b"memory=8388608",b"memory=4194304"),
                             (b"ctx=128",b"ctx=384"),(b"cases=16,errors=0",b"cases=16,errors=1"),
                             (b"cpu_lo=",b"cpu_lo=123"),(b"start=4294967096",b"start=1"),
                             (b"TIME,id=0",b"TIME,id=1")):
            with self.subTest(edit=after),self.assertRaises(ValueError):
                self.assertIn(before,raw)
                decode(raw.replace(before,after,1))
        for malformed in (raw[:-1],raw+raw,b"T64BENCH,CRASH\n"+raw):
            with self.assertRaises(ValueError):
                decode(malformed)

    def test_emulated_transport_round_trip_never_prices_hardware(self):
        harness = transport.Capture("test_materialize_only_requested_rom")
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        target = "sol5-submit"
        image = b"T64STATUS1T64WORK1submit"
        harness.images[target] = image
        with patch.dict(runner.IMAGES,{target:(len(image),image.hex())}):
            receipt = harness.invoke(target,output=sample())
            self.assertFalse(receipt["result"]["timing_usable"])
            self.assertEqual(receipt["terminal"],decoder.END)
            self.assertEqual(receipt["evidence"],"synthetic-capture")
            with self.assertRaises(ValueError):
                score(receipt)
            restore = harness.invoke("idle",start=target,output=transport.IDLE,
                                     after=harness.out/"capture.json")
            self.assertEqual(restore["state"],"idle")
            self.assertEqual(restore["sram_after"],receipt["sram_before"])

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.54
