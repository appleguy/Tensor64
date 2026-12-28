"""Synthetic T64INV receipts only. No card, console, model or original filenames needed."""
import json
import unittest
from contextlib import redirect_stderr
from io import StringIO

from scripts import tinybrain_inventory_log as inventory
from scripts import test_q8_capture as transport
from scripts.test_tinybrain_answer import receipt as answer_rows


TARGET = "tinybrain-inventory"
ANSWER = "tinybrain-answer"
V8 = ("TB360V8.GGUF", 239386336, [(4096, 467552)])


def receipt(files=(V8,), *, fs_type=3, maximum=60000):
    rows = [f"T64INV,BEGIN,build={inventory.BUILD},target=239386336",
            f"T64INV,FS,rc=0,type={fs_type},spc=8,sector=512,clusters=2000000,vol=1024,heap=2048"]
    for i, (name, size, extents) in enumerate(files):
        chunks = name.split("|")
        rows.append(f"T64INV,FILE,id={i},name={chunks[0]},bytes={size}")
        for part, chunk in enumerate(chunks[1:], 1):
            rows.append(f"T64INV,NAME,id={i},part={part},text={chunk}")
        for j, (lba, sectors) in enumerate(extents):
            rows.append(f"T64INV,EXT,id={i},i={j},lba={lba},sectors={sectors}")
        base = extents[0][0] if extents else 0
        rows.append(f"T64INV,MAP,id={i},rc=0,extents={len(extents)},base={base},contig={int(len(extents)==1)}")
    rows.append(f"T64INV,FREE,rc=0,free=100000,max={maximum},lba=524288,need=58444,fits={int(maximum>=58444)}")
    rows.append(f"T64INV,END,list=0,files={len(files)},maps=0,free_rc=0,unmount=0,release=0,denied=0,ok=1")
    return "\n".join(rows)+"\n"


def failed():
    return receipt(()).replace("list=0", "list=1").replace("ok=1", "ok=0")


class Inventory(unittest.TestCase):
    def test_deadline_scope_and_registry(self):
        self.assertEqual(transport.runner.IMAGES[TARGET][0], 278528)
        self.assertEqual(transport.runner.IMAGES[ANSWER][0], 393216)
        for fixture, timeout, error in ((ANSWER, 1800, "expected the authorized SC64 serial"),
                                        (TARGET, 301, "deadline above 300 seconds"),
                                        ("v6-qkv-distribution", 601, "deadline above 600 seconds")):
            err = StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit):
                transport.runner.main(["capture", fixture, "--timeout", str(timeout),
                                       "--serial", "invalid", "--rom", "-", "--out", "-"])
            self.assertIn(error, err.getvalue())

    def test_empty_fat32_and_exact_fit_exfat(self):
        r = inventory.verify(receipt((), maximum=58443).splitlines())
        self.assertTrue(r["inventory_usable"] and r["names_complete"])
        self.assertFalse(r["timing_usable"] or r["files"] or r["free"]["fits"])
        self.assertEqual(r["listing"], "empty")
        self.assertEqual(r["free"]["free_bytes"], 409600000)
        r = inventory.verify(receipt(fs_type=4, maximum=58444).splitlines())
        self.assertEqual(r["listing"], "gguf")
        self.assertEqual(r["files"][0]["name"], V8[0])
        self.assertEqual(r["free"]["max_bytes"], 58444*4096)
        self.assertEqual(r["free"]["fits"], 1)
        self.assertEqual(r["files"][0]["map"]["base"], 4096)

    def test_alias_only_and_fragmented_utf8(self):
        alias = ("TB360V%7E1.GGU", 0, [])
        r = inventory.verify(receipt([alias]).splitlines())
        self.assertEqual(r["listing"], "alias_only")
        self.assertFalse(r["names_complete"])
        self.assertEqual(r["files"][0]["name_kind"], "ggu_candidate")
        name = "x"*91 + "%C3|%A9%2C%20%25.gGuF"
        r = inventory.verify(receipt([alias, (name, 4097, [(8192, 8), (4096, 1)])]).splitlines())
        self.assertEqual(r["listing"], "gguf")
        self.assertFalse(r["names_complete"])
        self.assertEqual(r["files"][1]["name"], "x"*91 + "é, %.gGuF")
        self.assertFalse(r["files"][1]["map"]["contig"])
        self.assertFalse(r["files"][0]["map"]["contig"])

    def test_no_free_clusters_and_64bit_size(self):
        large = ("big.gguf", 1 << 32, [(8192, 8388608)])
        data = receipt([large], fs_type=4, maximum=0).replace("free=100000", "free=0").replace(
            "lba=524288", "lba=0")
        self.assertEqual(inventory.verify(data.splitlines())["free"]["max_bytes"], 0)

    def test_bad_names_indices_and_overlap(self):
        for bad in ("bad%2Fname.gguf", "bad%2|0name.gguf", "bad%Q1.gguf", "a%00.ggu",
                    "a.bin", ".gguf", "x"*93+".gguf", "a%FF.gguf"):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                inventory.verify(receipt([(bad, 0, [])]).splitlines())
        for extents in ([(8192, 8), (8200, 1)], [(8192, 1), (8208, 8)], [(8192, 8), (8192, 1)]):
            with self.subTest(extents=extents), self.assertRaises(ValueError):
                inventory.verify(receipt([("other.gguf", 4097, extents)]).splitlines())
        with self.assertRaises(ValueError):
            inventory.verify(receipt([V8, ("other.gguf", 1, [(4096, 1)])]).splitlines())

    def test_legal_limits(self):
        extents = [(2048+i*16, 8) for i in range(65)]
        many = [(f"{i}.gguf", 0, []) for i in range(32)]
        many[0] = ("0.gguf", 64*4096, extents[:64])
        self.assertEqual(len(inventory.verify(receipt(many).splitlines())["files"]), 32)
        for files in (many + [("extra.gguf", 0, [])], [("many.gguf", 65*4096, extents)]):
            with self.assertRaises(ValueError):
                inventory.verify(receipt(files).splitlines())

    def test_invalid_identity_geometry_or_result(self):
        data = receipt()
        for old, new in (
            ("build=", "build=f"), ("target=239386336", "target=1"), ("type=3", "type=2"),
            ("spc=8", "spc=6"), ("sector=512", "sector=1024"), ("clusters=2000000", "clusters=70000"),
            ("heap=2048", "heap=4294967295"), ("FILE,id=0", "FILE,id=1"), ("EXT,id=0", "EXT,id=1"),
            ("i=0", "i=1"), ("lba=4096", "lba=4097"), ("sectors=467552", "sectors=467551"),
            ("bytes=239386336", "bytes=18446744073709551616"), ("contig=1", "contig=0"),
            ("base=4096", "base=4097"), ("extents=1", "extents=2"), ("free=100000", "free=59999"),
            ("need=58444", "need=58443"), ("fits=1", "fits=0"), ("lba=524288", "lba=4096"),
            ("files=1", "files=2"), ("denied=0", "denied=1"), ("release=0", "release=2"),
            ("unmount=0", "unmount=1"), ("maps=0", "maps=1"), ("ok=1", "ok=0")):
            self.assertIn(old, data)
            with self.subTest(old=old), self.assertRaises(ValueError):
                inventory.verify(data.replace(old, new).splitlines())
        for rows in (data.splitlines()[:-1], data.splitlines()+["T64INV,FAIL"], data.splitlines()*2):
            with self.assertRaises(ValueError):
                inventory.verify(rows)

    def test_rejected_listing_never_reports_absence(self):
        bad_map = receipt([("x.gguf", 50, [])]).replace("MAP,id=0,rc=0", "MAP,id=0,rc=3").replace(
            "maps=0", "maps=1").replace("ok=1", "ok=0")
        bad_scan = receipt(()).replace("FREE,rc=0,free=100000,max=60000,lba=524288",
            "FREE,rc=4,free=0,max=0,lba=0").replace("fits=1", "fits=0").replace(
            "free_rc=0", "free_rc=4").replace("ok=1", "ok=0")
        for text in (failed(), bad_map, bad_scan):
            with self.assertRaises(ValueError):
                inventory.verify(text.splitlines())
            diag = inventory.verify(text.splitlines(), rejected=True)
            self.assertFalse(diag["inventory_usable"])
            self.assertNotIn("files", diag)
        for text in (receipt(), failed().replace("release=0", "release=1"),
                     failed().replace("denied=0", "denied=1"), failed().replace("unmount=0", "unmount=1"),
                     failed().replace("list=1", "list=0"), failed().replace("build=", "build=9")):
            with self.assertRaises(ValueError):
                inventory.verify(text.splitlines(), rejected=True)


class Handback(unittest.TestCase):
    invoke = transport.Capture.invoke

    def setUp(self):
        transport.Capture.setUp(self)
        for key in (TARGET, ANSWER):
            data = b"T64STATUS1T64WORK1" + key.encode()
            self.images[key] = data
            transport.runner.IMAGES[key] = (len(data), data.hex())

    def test_variable_answer_terminal_rechecked_on_handback(self):
        rows = answer_rows()
        r = self.invoke(ANSWER, output=("\n".join(rows)+"\n").encode())
        self.assertEqual(r["terminal"], rows[-1])
        self.assertFalse(r["result"]["completed_sd_answer"] or r["result"]["timing_usable"])
        prior = self.out/"capture.json"
        result = self.invoke("idle", start=ANSWER, after=prior, output=transport.IDLE)
        self.assertEqual(result["state"], "idle")
        prior.with_name("usb.log").write_bytes((rows[-1]+"\n").encode())
        with self.assertRaises(ValueError):
            self.invoke("idle", start=ANSWER, after=prior, label="truncated")
        self.assertFalse(self.link.synced)

    def test_answer_capture_rejects_host_and_unsupported(self):
        for rows in (answer_rows(mode="host"), answer_rows((), (), "unsupported", "mount")):
            data = ("\n".join(rows)+"\n").encode()
            mode = transport.runner.logs.verify(ANSWER, data)["mode"]
            with self.assertRaisesRegex(ValueError, "answer guest on SD"):
                self.invoke(ANSWER, output=data, label=mode)

    def test_success_and_explicit_idle(self):
        result = self.invoke(TARGET, output=receipt().encode())
        self.assertEqual(result["terminal"], inventory.TERMINALS[1])
        self.assertFalse(result["automatic_restore"])
        self.assertEqual(result["sram_after"], result["sram_before"])
        returned = self.invoke("idle", start=TARGET, after=self.out/"capture.json", output=transport.IDLE)
        self.assertEqual(returned["state"], "idle")

    def test_clean_failure_idle_only(self):
        with self.assertRaisesRegex(ValueError, "wrong or unsuccessful guest terminal"):
            self.invoke(TARGET, output=failed().encode())
        prior = self.out/"capture.json"
        with self.assertRaises(ValueError):
            self.invoke("idle", start=TARGET, after=prior, label="not-success")
        self.assertFalse(self.link.synced)
        with self.assertRaises(ValueError):
            self.invoke("reduce", start=TARGET, rejected_guest=prior, label="not-idle")
        self.assertFalse(self.link.synced)
        r = self.invoke("idle", start=TARGET, rejected_guest=prior, output=transport.IDLE)
        self.assertEqual(r["expected_sram"], r["sram_after"])
        self.assertEqual(json.loads(prior.read_text())["status"], "failed")
        prior.with_name("usb.log").write_bytes(failed().replace("list=1", "list=2").encode())
        with self.assertRaises(ValueError):
            self.invoke("idle", start=TARGET, rejected_guest=prior, label="changed")
        self.assertFalse(self.link.synced)

    def test_rejected_incomplete_or_unsafe_cannot_restore(self):
        for i, text in enumerate((failed().replace("denied=0", "denied=1"),
                                  failed().replace("release=0", "release=2"),
                                  failed().replace("unmount=0", "unmount=1"),
                                  failed().replace("build=", "build=f"),
                                  failed().splitlines()[-1]+"\n")):
            with self.assertRaises(ValueError):
                self.invoke(TARGET, output=text.encode(), label=f"failed-{i}")
            with self.assertRaises(ValueError):
                self.invoke("idle", start=TARGET, rejected_guest=self.out/"capture.json", label=f"refuse-{i}")
            self.assertFalse(self.link.synced)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.289
