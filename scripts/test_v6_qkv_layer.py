"""V6QL tests for the aligned layer-three train and its output consumers."""
import unittest

from codesign.event_sim.v6_qkv_boundary import aligned, parts_at
from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet
from scripts.test_v6_qkv_train import diagnostic
import v6_qkv_layer_log as layer
from v6_qkv_train_log import LANDING, geometry


TARGET = "v6-qkv-layer"


def receipt(physical=True, early=False, origin=0):
    lines, emit = packet("V6QL")

    def tick(n):
        return (origin+n) % 2**32

    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if physical else "fallback"
    off, on = (0x5b000000, 0x5b060000) if physical else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if physical else 0, ok=1)
    emit("BOOT", build="v6ql28", memory=8388608, schema=1, cases=10)
    emit("PLAN", arms="frrfrffrfr", diag_first=8, layer=3, live=34,
         qkv_lens=24, qkv_bytes=611328, o_lens=13, o_bytes=312576)
    emit("LEASE", start=tick(0), land_end=tick(100), scratch_end=tick(120), land_lines=14872, scratch_lines=1536)
    emit("PREFLIGHT", raw_words=384, raw_bad=0, guard_bad=0, ok=1)
    for i, arm in enumerate("frrfrffrfr"):
        t = 1000+i*50000
        full = arm == "f"
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if physical else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=46000, ok=1)
        emit("PRE", id=i, seed=int(i>=4), q_lo=tick(t+200), q_hi=tick(t+220), v_lo=tick(t+100),
             v_hi=tick(t+180 if full else t+150), pi_lo=tick(t+230), pi_hi=tick(t+890),
             q_status=1, v_status=8, q_lines=48, v_lines=3264 if full else 512)
        emit("SETUP", id=i, act_lo=tick(t), act_hi=tick(t+20), const_lo=tick(t+60), const_hi=tick(t+70),
             phase_lo=tick(t+30), phase_hi=tick(t+51))
        base = t+30900
        emit("CASE", id=i, arm=arm, diag=int(i>=8), start=tick(t+900), qkv_end=tick(base), end=tick(base+14000),
             qkv_lens=24, qkv_bytes=611328, o_lens=13, o_bytes=312576, qk_mask=65535, v_mask=15, o_mask=4095,
             weight_lines=10560 if full else 0, o_lines=528 if full else 96)
        emit("PHASE", id=i, rope=tick(base+100), append=tick(base+200), attention=tick(base+400),
             attention_end=tick(base+600), prep=tick(base+800), prep_end=tick(base+1000), o=tick(base+1200))
        if i >= 8:
            work = []

            def split(kind, **data):
                if kind == "PI":
                    emit(kind, **data)
                else:
                    work.append((kind, data))

            diagnostic(split, i, "t", tick(t+900), (0, 0))
            last = 0
            for p in layer.output_cuts():
                b = p["band"]-20
                launch = max(last, 1000*(b-2) if b >= 4 else 0)+10
                join = max(launch+30, 250+400*(b-1) if early and b <= 3 else 1000*(b+1)+50)
                ready = p.pop("ready")
                emit("PI", id=i, **p, open=tick(base+launch), len=tick(base+launch+10), join=tick(base+join),
                     idle=tick(base+join+10), clear=tick(base+join+20),
                     status=8 if early and b <= 3 else 1, ready=ready)
                last = join+20
            for kind, data in work:
                emit(kind, **data)
            for b in range(12):
                emit("O", id=i, band=b, lo=tick(base+1500+1000*b), hi=tick(base+2000+1000*b))
        emit("CHECK", id=i, raw_bad=0, qkv_bad=0, kv_bad=0, attn_bad=0, o_bad=0, bytes_bad=0,
             guard_bad=0, dmem_bad=0, ok=1)
    emit("END", mode=mode, cases=10, errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Layer(unittest.TestCase):
    def test_registry_and_transport(self):
        self.assertEqual(runner.IMAGES[TARGET], (8175616, "5bac7913f48cc0df8492099b4cffd22012c2383bc41731d5897fc7661b650051"))
        sources = list(run_q8_mac.SOURCES)
        self.assertLess(sources.index("v6_qkv_owned_log"), sources.index("v6_qkv_layer_log"))
        self.assertLess(sources.index("v6_qkv_layer_log"), sources.index("q8_capture_log"))
        for physical in (True, False):
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(receipt(physical))
            self.assertEqual(wire.result(TARGET, 0)["timing_usable"], physical)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"V6QL,FAIL,reason=layer_oracle\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)

    def test_aligned_map(self):
        plan = parts_at(aligned(relocate_l0=True)[3])
        output = list(layer.output_cuts())
        self.assertEqual(len(output), 13)
        self.assertEqual(sum(r["bytes"] for r in output), 312576)
        cuts = list(geometry("t")) + output
        self.assertEqual([c["seq"] for c in cuts], list(range(37)))
        for i, name in enumerate(plan):
            if name in ("Q0", "V0"):
                continue
            rx = [r for r in cuts if r["band"] == i]
            self.assertEqual([(p["src"] - 0x10000000 + 0x1ba0000, p["off"], p["bytes"]) for p in rx],
                             plan[name])
            self.assertEqual([p["ready"] for p in rx], [0]*(len(rx)-1)+[1])
            self.assertTrue(all(p["dst"] == LANDING[i%4 if i>=16 else 0]+p["off"] for p in rx))

    def test_wrap_and_nonblocking_progress(self):
        for early in (True, False):
            for physical in (True, False):
                for origin in (-1050, -431905, -434900):
                    r = layer.verify(receipt(physical, early, origin).decode().splitlines())
                    self.assertEqual(r["timing_usable"], physical)
                    for c in r["cases"]:
                        self.assertEqual((c["total"], c["qkv"], c["after_qkv"]), (44000, 30000, 14000))
                        self.assertEqual([c["setup"][k] for k in ("act", "const", "phase")], [20, 10, 21])
                        self.assertEqual(len(c["pi"]), 37 if c["diag"] else 0)
                        self.assertEqual(len(c["o"]), 12 if c["diag"] else 0)

    def test_phase_progress_slot_and_result_errors(self):
        raw = receipt(early=True)
        for src, dst in ((b"qkv_lens=24", b"qkv_lens=25"), (b"o_bytes=312576", b"o_bytes=341000"),
                         (b"const_hi=1070", b"const_hi=1101"), (b"phase_hi=1051", b"phase_hi=1070"),
                         (b"o_mask=4095", b"o_mask=2047"), (b"o_lines=96", b"o_lines=0"),
                         (b"o_lines=528", b"o_lines=576"), (b"rope=32000", b"rope=32200"),
                         (b"open=431910", b"open=431900"), (b"len=431920", b"len=432001"),
                         (b"join=432150", b"join=432051"), (b"clear=432170,status=8", b"clear=432170,status=1"),
                         (b"src=276367616", b"src=276367632"), (b"open=433910", b"open=433800"),
                         (b"band=26,off=6400", b"band=26,off=0"), (b"band=30,off=23808", b"band=30,off=0"),
                         (b"O,id=8,band=11", b"O,id=8,band=10"), (b"kv_bad=0,attn_bad=0", b"kv_bad=0,attn_bad=1"),
                         (b"o_bad=0", b"o_bad=1"), (b"bytes_bad=0", b"bytes_bad=71131"),
                         (b"restored=1\n", b"restored=0\n")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                layer.verify(raw.replace(src, dst, 1).decode().splitlines())


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.240
