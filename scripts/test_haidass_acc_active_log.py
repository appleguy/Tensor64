"""HAP, HPR and HPN joint polls, placement, preparation and Count wrap."""
import unittest

from scripts.test_q8_capture import runner, run_q8_mac
from scripts.test_v6_paired_runs import packet

TARGET = "haidass-acc-active"
ROW_TARGET = "haidass-prefix-row"
PANEL_TARGET = "haidass-prefix-panel"


def receipt(image_c=True, *, row=False, panel=False):
    if panel:
        prefix, build, order = "HPN", "hpn28r1", "aAbBcCdDabdcABDCBCADbcadcdbaCDBADACBdacb"
    else:
        prefix, build = ("HPR", "hpr28r1") if row else ("HAP", "hap28r1")
        order = "aAbBaABbAbaBbBAaBabA"
    lines, emit = packet(prefix)
    boot, tuned = 0x03071240, 0x000f0028
    mode = "image_c" if image_c else "fallback"
    on, off = (0x5b060000, 0x5b000000) if image_c else (0, 0)
    emit("IMAGE", mode=mode, boot=boot, tuned=tuned, fast_raw=off, trace_raw=0x08000000 if image_c else 0, ok=1)
    emit("BOOT", build=build, memory=8388608, schema=1, cases=len(order))
    if panel:
        emit("PLAN", arms=order, rows=4, outputs=224, k=512, cart="0x10576c00", dram=6962928, next=7078512,
             act=4306736, sums=4307760, out=4293424, pitch=26880, panel=4981872,
             bytes=57792, pi_bytes=37888, sp_bytes=90176)
    elif row:
        emit("PLAN", arms=order, rows=4, outputs=224, k=512, cart="0x10576c00", dram=6962928, next=7078512,
             act=7507952, sums=7508976, out=7494640, alt_act=4306736, alt_sums=4307760, alt_out=4293424,
             pitch=26880, bytes=57792, pi_bytes=37888, sp_bytes=90176, requests=417)
    else:
        emit("PLAN", arms=order, rows=4, outputs=224, k=512, cart="0x1010e1c0", dram=6962928, next=7020720,
             act=7507952, sums=7508976, out=7494640, pitch=26880, bytes=57792, sp_bytes=90176, requests=417)
    for i, code in enumerate(order):
        arm, active = code.lower(), int(code.isupper())
        pi1 = (120100, 51000, 120000, 120050)[i % 4] if active else 50
        sp1 = 120000
        if row and i == 6:
            pi1 = sp1 = 1000  # both finished by the first sample
        wall = max(pi1, sp1)+15
        packed = int(panel and arm in "bd")
        cost = 1536*packed
        if panel:
            imem = dict(a=1856, b=1840, c=1840, d=1816)[arm]
            extra = dict(requests=417-168*packed-49*int(arm in "cd"))
        else:
            imem, extra = (1856 if row or arm=="b" else 1616), {}
        emit("PROFILE", id=i, mode=mode, boot=boot, data=tuned if image_c else boot, restored=boot,
             fast_on=on, fast_end=on, fast_off=off, window=wall+cost+200, ok=1)
        emit("CASE", id=i, arm=arm, active=active, warmup=int(i < (8 if panel else 4)), imem=imem, **extra,
             setup=800, pi=pi1 if active else 0, submit=30, wait=sp1-980, total=sp1-950,
             tail=max(0, pi1-sp1), wall=wall)
        # Wrap between completions on HAP/HPR and inside HPN's first pack.
        t = 200000*(i-2)+300 if panel else 200000*(i-1)-80000
        stamps = dict(wall0=0, len0=40, len1=50, setup0=90, setup1=890, sp0=950, issued=980,
                      pi_prev=max(980, pi1-50) if active else pi1, pi1=pi1,
                      sp_prev=max(980, sp1-50), sp1=sp1, wall1=wall)
        emit("STAMP", id=i, **{k: (t+v) % 2**32 for k, v in stamps.items()})
        emit("IO", id=i, wr_len=(37887 if row or panel else 57791)*active, first=active, at_sp=active,
             idle=8*active, before=3 if i else 1, after=3)
        if row or panel:
            # Polls every 50 Count from 1000 through both completions.
            p, s = (pi1-1000)//50 if active else 0, (sp1-1000)//50
            emit("POLL", id=i, samples=max(p, s)+1, pi_busy=p, sp_live=s, dma_busy=s//2,
                 dma_full=min(2, s), pi_sp=min(p, s), pi_dma=min(p, s)//2)
        if panel:
            emit("PACK", id=i, packed=packed, wide=int(arm in "cd"), bytes=4096*packed,
                 pack0=(t-cost-17) % 2**32, pack1=(t-17) % 2**32, reformat=cost,
                 charged=wall+cost+17, bad=0)
        emit("CHECK", id=i, words=896, out_bad=0, carrier_bad=0, pi_bad=0,
             guard_bad=0, act_bad=0, dmem_bad=0, imem_bad=0, ok=1)
    emit("END", mode=mode, cases=len(order), errors=0, restored=1)
    return ("\n".join(lines)+"\n").encode()


class Active(unittest.TestCase):
    def test_joint_polls_and_wrap(self):
        self.assertEqual(runner.IMAGES[TARGET], (
            1179648, "0f4a811e83796a1869bd91c348c14f86d2ed5f91ad77a89139d83e07063ef583"))
        modules = list(run_q8_mac.SOURCES)
        self.assertLess(modules.index("v6_value_rsp_log"), modules.index("haidass_acc_active_log"))
        self.assertLess(modules.index("haidass_acc_active_log"), modules.index("q8_capture_log"))
        for image_c in (True, False):
            raw = receipt(image_c)
            result = runner.logs.verify(TARGET, raw)
            wire = runner.Wire(None, None, TARGET)
            wire.text.extend(raw.replace(b"\n", b"\r\n\0").rstrip(b"\0"))
            self.assertEqual(wire.result(TARGET, 0), result)
            self.assertEqual(result["timing_usable"], image_c)
            self.assertEqual(result["warmup_ids"], list(range(4)))
            self.assertEqual(result["measured_ids"], list(range(4, 20)))
            self.assertEqual(len(result["profiles"]), 20)
            cases = result["cases"]
            self.assertEqual([cases[i]["tail"] for i in (0, 1, 3, 6)], [0, 0, 50, 0])
            self.assertEqual(cases[1]["stamp"]["sp1"], 40000)
            self.assertEqual(cases[1]["pi"], 51000)
            for j in range(4, 20, 4):
                self.assertEqual({(c["arm"], c["active"]) for c in cases[j:j+4]},
                                 {("a", 0), ("a", 1), ("b", 0), ("b", 1)})

    def test_impossible_busy_samples(self):
        # Keeping durations untouched, change only the previous-poll
        # observation in the four possible combinations.
        raw = receipt()
        for i, key, replacement in ((0, "pi_prev", 49), (1, "sp_prev", 50000), (3, "pi_prev", 119999),
                                    (6, "sp_prev", 119975), (1, "pi_prev", 979)):
            with self.subTest(i=i, key=key):
                lines = raw.decode().splitlines()
                index = next(j for j, s in enumerate(lines) if s.startswith(f"HAP,STAMP,id={i},"))
                parts = lines[index].split(",")
                origin = int(parts[3].split("=")[1])
                lines[index] = ",".join(f"{key}={(origin+replacement)%2**32}" if s.startswith(key+"=") else s
                                        for s in parts)
                with self.assertRaises(ValueError):
                    runner.logs.verify(TARGET, ("\n".join(lines)+"\n").encode())

    def test_no_previous_busy_poll(self):
        # Completion on the first joint sample keeps the issued timestamp.
        raw = receipt().replace(b"first=1,at_sp=1", b"first=3,at_sp=3", 1)
        raw = raw.replace(b"pi_prev=4294938246", b"pi_prev=4294888276", 1)
        stamp = runner.logs.verify(TARGET, raw)["cases"][1]["stamp"]
        self.assertEqual(stamp["pi_prev"], stamp["issued"])

    def test_invalid_timing_or_result(self):
        raw = receipt()
        for key in ("build", "arms", "next", "requests", "window", "restored", "fast_on",
                    "arm", "active", "warmup", "imem", "setup", "pi", "submit", "wait", "total", "tail",
                    "wall", "wr_len", "first", "at_sp", "idle", "before", "after", "words", "out_bad",
                    "carrier_bad", "pi_bad", "guard_bad", "act_bad", "dmem_bad", "imem_bad", "errors"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                marker = (","+key+"=").encode()
                left, right = raw.split(marker, 1)
                value = right.split(b",", 1)[0].split(b"\n", 1)[0]
                runner.logs.verify(TARGET, left+marker+b"7"+right[len(value):])
        for src, dst in ((b"at_sp=1", b"at_sp=0"), (b"wr_len=57791", b"wr_len=0"),
                         (b"pi=51000", b"pi=51001"), (b"tail=50", b"tail=49"),
                         (b"END,mode=image_c", b"END,mode=fallback"), (b"HAP,CASE,", b"HAC,CASE,")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw.replace(src, dst, 1))

    def test_extra_records_and_terminal(self):
        for raw in (receipt()+receipt(), receipt()[:-1], b"HAP,FAIL,reason=guard\n"+receipt()):
            with self.assertRaises(ValueError):
                runner.logs.verify(TARGET, raw)
        wire = runner.Wire(None, None, TARGET)
        wire.text.extend(b"HAP,FAIL,reason=pi\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(TARGET, 0)


class PrefixRow(unittest.TestCase):
    def test_placement_and_joint_polls(self):
        self.assertEqual(runner.IMAGES[ROW_TARGET], (
            5767168, "d27865855978a53126146b78e89097d40a61a70e48791f165853a5e1f7461f63"))
        for image_c in (True, False):
            raw = receipt(image_c, row=True)
            wire = runner.Wire(None, None, ROW_TARGET)
            wire.text.extend(raw)
            result = wire.result(ROW_TARGET, 0)
            self.assertEqual(result["timing_usable"], image_c)
            self.assertEqual(result["warmup_ids"], list(range(4)))
            self.assertEqual(result["measured_ids"], list(range(4, 20)))
            cases = result["cases"]
            self.assertEqual({c["imem"] for c in cases}, {1856})
            self.assertEqual([c["io"]["wr_len"] for c in cases], [37887*c["active"] for c in cases])
            self.assertEqual([c["poll"]["samples"] for c in cases[:4]], [2381, 2381, 2381, 2382])
            self.assertEqual(cases[6]["poll"], dict(id=6, samples=1, pi_busy=0, sp_live=0,
                                                     dma_busy=0, dma_full=0, pi_sp=0, pi_dma=0))
            self.assertEqual(cases[1]["stamp"]["sp1"], 40000)
            self.assertEqual(cases[3]["poll"]["pi_busy"], cases[3]["poll"]["sp_live"]+1)
            self.assertEqual(cases[14]["poll"]["pi_busy"], cases[14]["poll"]["sp_live"])

    def test_bad_placement_and_counters(self):
        raw = receipt(row=True)
        for src, dst in ((b"hpr28r1", b"hap28r1"), (b"alt_act=4306736", b"alt_act=7507952"),
                         (b"next=7078512", b"next=7020720"), (b"pi_bytes=37888", b"pi_bytes=57792"),
                         (b"wr_len=37887", b"wr_len=57791"), (b"imem=1856", b"imem=1616"),
                         (b"POLL,id=0", b"POLL,id=1"), (b"samples=2381", b"samples=2380"),
                         (b"pi_busy=0", b"pi_busy=1"), (b"pi_sp=1000", b"pi_sp=999"),
                         (b"dma_full=2", b"dma_full=2381"), (b"pi_dma=500", b"pi_dma=1001"),
                         (b"pi_dma=1190", b"pi_dma=1189"), (b"HPR,POLL,", b"HAP,POLL,"),
                         (b"samples=2382,pi_busy=2381", b"samples=2383,pi_busy=2382"),
                         (b"restored=1\n", b"restored=0\n"), (b"carrier_bad=0", b"carrier_bad=1")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(ROW_TARGET, raw.replace(src, dst, 1))
        for target, trace in ((TARGET, raw), (ROW_TARGET, receipt()), (ROW_TARGET, raw+raw)):
            with self.subTest(target=target), self.assertRaises(ValueError):
                runner.logs.verify(target, trace)
        wire = runner.Wire(None, None, ROW_TARGET)
        wire.text.extend(b"HPR,FAIL,reason=pi\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(ROW_TARGET, 0)


class PrefixPanel(unittest.TestCase):
    def test_arms_and_pack_wrap(self):
        self.assertEqual(runner.IMAGES[PANEL_TARGET], (
            5767168, "e296fc3e9f27637f7ba3a99b1d05d9073f3094727b038948655bbdc8f0b204c6"))
        for image_c in (True, False):
            wire = runner.Wire(None, None, PANEL_TARGET)
            wire.text.extend(receipt(image_c, panel=True))
            result = wire.result(PANEL_TARGET, 0)
            self.assertEqual(result["timing_usable"], image_c)
            self.assertEqual(result["warmup_ids"], list(range(8)))
            self.assertEqual(result["measured_ids"], list(range(8, 40)))
            cases = result["cases"]
            self.assertEqual([c["requests"] for c in cases[:8:2]], [417, 249, 368, 200])
            self.assertEqual([c["pack"]["bytes"] for c in cases[:8:2]], [0, 4096, 0, 4096])
            self.assertEqual(sum(c["active"] for c in cases), 20)
            self.assertGreater(cases[2]["pack"]["pack0"], cases[2]["pack"]["pack1"])
            for c in cases:
                pack = c["pack"]
                self.assertEqual(pack["charged"], c["wall"] + pack["reformat"] + 17)
                self.assertEqual(pack["wide"], int(c["arm"] in "cd"))

    def test_invalid_panel_or_charge(self):
        raw = receipt(panel=True)
        for src, dst in ((b"hpn28r1", b"hpr28r1"), (b"cases=40", b"cases=20"),
                         (b"panel=4981872", b"panel=4981888"), (b"imem=1816", b"imem=1840"),
                         (b"requests=249", b"requests=417"), (b"requests=368", b"requests=249"),
                         (b"arm=d,active=1,warmup=1", b"arm=d,active=1,warmup=0"),
                         (b"PACK,id=2", b"PACK,id=3"), (b"packed=1", b"packed=0"),
                         (b"wide=1", b"wide=0"), (b"bytes=4096", b"bytes=0"),
                         (b"pack1=283", b"pack1=300"), (b"reformat=1536", b"reformat=0"),
                         (b"charged=121568", b"charged=121551"), (b"charged=120032", b"charged=120015"),
                         (b"window=121751", b"window=121568"), (b",bad=0", b",bad=1"),
                         (b"samples=2381", b"samples=2382"), (b"wr_len=37887", b"wr_len=57791"),
                         (b"HPN,PACK,", b"HPR,PACK,"), (b"errors=0", b"errors=1")):
            self.assertIn(src, raw)
            with self.subTest(src=src), self.assertRaises(ValueError):
                runner.logs.verify(PANEL_TARGET, raw.replace(src, dst, 1))
        for target, trace in ((ROW_TARGET, raw), (PANEL_TARGET, receipt(row=True)), (PANEL_TARGET, raw[:-1])):
            with self.assertRaises(ValueError):
                runner.logs.verify(target, trace)
        wire = runner.Wire(None, None, PANEL_TARGET)
        wire.text.extend(b"HPN,FAIL,reason=profile\n")
        with self.assertRaisesRegex(ValueError, "unsuccessful guest terminal"):
            wire.result(PANEL_TARGET, 0)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.75
# HPR · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.89
# HPN · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.92
