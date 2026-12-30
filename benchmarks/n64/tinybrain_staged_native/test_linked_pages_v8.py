"""Repeated visits and forced reloads for the ordinary packed reader."""
import unittest

from linked_pages_v8 import IMAGES, Q4_ROLES, dmem, replay
from linked_page_trace import check, decode_epochs


class LinkedPages(unittest.TestCase):
    def test_same_role_after_drain(self):
        doc = replay([[("down_q4", 2)], [("down_q4", 1)]], 32)
        self.assertEqual([v["load"] for v in doc["visits"]], [True, False, True])
        self.assertEqual([v["constants"] for v in doc["visits"]], [16, 0, 16])
        self.assertEqual([d["after"] for d in doc["drains"]], [1, 2])
        self.assertTrue(all(v["id"] == "q4s" for v in doc["visits"]))

    def test_q4_to_q4s(self):
        # Two consumers per shared band. Count physical loads, not tag lookups.
        batch = [("gate", 2), ("up", 2)] * 8
        for mask, loads in ((0, 1), (63, 1), (16, 16), (8, 16)):
            rows = replay([batch], mask)["visits"]
            self.assertEqual([v["request"] for v in rows], list(range(32)))
            self.assertEqual(sum(v["load"] for v in rows), loads)
            self.assertEqual(sum(v["constants"] for v in rows), loads*16)
            self.assertTrue(all((v["ticks"] > 0) == v["load"] for v in rows))
            for i, row in enumerate(rows):
                bit = 3 + (i // 2) % 2
                self.assertEqual(row["id"], "q4s" if mask & (1 << bit) else "q4")

    def test_full_decode_geometry(self):
        result = replay(decode_epochs(), 63)
        self.assertEqual(len(result["drains"]), 145)
        self.assertEqual([p["id"] for p in result["pages"]], list(IMAGES))
        visits = result["visits"]
        self.assertEqual({name:sum(v["id"] == name and v["load"] for v in visits)
                          for name in IMAGES},
                         dict(q4=0, q4s=108, q6=24, q8=12, strip=1, head=1))
        self.assertEqual(sum(v["op"] == "project" for v in visits), 384+768+576+308)
        self.assertEqual(sum(v["op"] == "scan" for v in visits), 39)
        self.assertEqual(visits[-1]["op"], "scan")
        self.assertFalse(visits[-1]["load"])

    def test_q6_down_reuses_only_scheduled_low_page(self):
        epochs = tuple(decode_epochs())
        control = replay(epochs, 63, strip="scheduled", q4s="qw")
        trial = replay(epochs, 63, strip="scheduled", q4s="qw", q6_down="scheduled")
        self.assertEqual(trial["drains"], control["drains"])
        self.assertEqual(trial["pages"], control["pages"])
        affected = []
        for before, after in zip(control["visits"], trial["visits"], strict=True):
            if before["role"] != "down_q6":
                self.assertEqual(before, after)
                continue
            affected.append(after)
            self.assertEqual(before["id"], "q6")
            self.assertEqual(after["id"], "strip")
            self.assertEqual(before["load"], after["load"])
            self.assertEqual(before["constants"], after["constants"])
        self.assertEqual(len(affected), 288)
        self.assertEqual(sum(row["load"] for row in affected), 24)
        with self.assertRaisesRegex(ValueError, "scheduled strip"):
            replay(epochs, 63, q6_down="scheduled")

    def test_ares_join_and_order(self):
        doc = replay([[("q",2)]], 1)
        symbols = dict(tb_pk_q4s_start=(0x80001000,0), tb_pk_q4s_end=(0x80001340,0),
                       q4_constants=(0x80002000,16))
        rows = ["dma_start,0,0,1000,1000,340,0,0",
                "dma_complete,1,0,340,1340,340,0,0",
                "dma_start,2,0,fa0,2000,10,0,0",
                "dma_complete,3,0,fb0,2010,10,0,0",
                "rsp_enter,4,00000000,0,0,0,0,0",
                "rsp_enter,5,00000000,0,0,0,0,0"]
        self.assertEqual(check(doc,symbols,rows), dict(imem=1, constants=1, entry=2))
        for bad in (rows[:1], rows[:3]+rows[4:], rows[:-1], rows+rows[-1:],
                    rows[:-1]+[rows[-1].replace("00000000","00000020")],
                    rows[2:4]+rows[:2]+rows[4:]):
            with self.assertRaises(ValueError):
                check(doc,symbols,bad)

    def test_head_begin_always_uploads(self):
        rows = replay([[("head",308)], [("head",308)]], 0)["visits"]
        self.assertEqual([(v["request"], v["id"]) for v in rows if v["load"]],
                         [(0,"head"), (0,"strip"), (308,"head"), (308,"strip")])
        self.assertEqual(sum(v["constants"] for v in rows), 64)

    def test_windows_and_dmem(self):
        self.assertEqual(Q4_ROLES, ("q","k","o","gate","up","down_q4"))
        doc = replay([[("q",1)]], 1)
        self.assertEqual([(p["address"],p["pc"]) for p in doc["pages"]],
                         [(0,0), (0,32), (0,0), (0,0), (2048,2048), (0,0)])
        for name, width, end in (("q4",768,0xfd0), ("q4s",768,0xfd4), ("q4s",512,0xfd4),
                                 ("q6",512,0xfd0), ("strip",768,0xfd0),
                                 ("q8",768,0xb00), ("head",832,0xfd0)):
            self.assertEqual(max(b for _,b in dmem(name,width).values()), end)
        self.assertEqual(dmem("q4s",512)["raw"], (0xc00,0xc80))
        self.assertEqual(dmem("head",832)["preserved_q6"], dmem("strip",768)["constants"])

    def test_reject_invalid(self):
        for epoch in ([], [("head",307)], [("gate",1),("down_q4",1)], [("v",0)], [("q8",1)]):
            with self.assertRaises(ValueError):
                replay([epoch], 0)
        for mask in (-1, 64, True):
            with self.assertRaises(ValueError):
                replay([[("q",1)]],mask)
        with self.assertRaises(ValueError):
            dmem("strip",512)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
