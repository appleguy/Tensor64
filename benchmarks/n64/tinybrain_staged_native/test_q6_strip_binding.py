"""Exercise planner, linked spans and SDK selection without an SDK or device."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joint_imem_v8 as imem
import linked_pages_v8 as pages
import planned_session


def symbols(strip):
    rows = []
    for i, (name, (size, _, _, _)) in enumerate(pages.images(strip).items()):
        lo = 0x80001000 + 4096*i
        rows.extend([f"{lo:x} R tb_pk_{name}_start", f"{lo+size:x} R tb_pk_{name}_end"])
    return "\n".join(rows)


class StripBinding(unittest.TestCase):
    def test_assemble_from_repository(self):
        calls = []
        def sdk(*args, **kw):
            calls.append((args, kw))
            return pages.STRIP_ZHASH + "  build/q6_strip.bin"

        imem.assemble_strip(sdk, "/link", "/sdk")
        source = calls[0][1]["data"]
        self.assertIn("#include <rsp.inc>", source)
        self.assertNotIn('../v6_head_pipeline/strip.S', source)
        self.assertIn((imem.HERE.parent / "v6_head_pipeline/strip.S").read_text(), source)
        self.assertEqual(calls[1][0][-1], "build/q6_strip.bin")
        self.assertTrue(all(kwargs["directory"] == "/link" for _, kwargs in calls))
        with self.assertRaisesRegex(ValueError, "assembled q6_strip differs from selected schedule"):
            imem.assemble_strip(lambda *args, **kwargs: "stale", "/link", "/sdk")

    def test_sized_images(self):
        old = pages.images()
        new = pages.images("scheduled")
        self.assertEqual([n for n in new if old[n] != new[n]], ["strip"])
        self.assertEqual(old["strip"][:3], (928, 0, 3))
        self.assertEqual(new["strip"][:3], (1720, 0, 3))
        self.assertEqual(new["q6"][:3], (672, 32, 2))
        self.assertLessEqual(new["strip"][0], new["head"][1])
        for source, wrong in (("scheduled", "stock"), ("stock", "scheduled")):
            self.assertEqual(imem.linked_strip(symbols(source)), source)
            with self.assertRaises(ValueError):
                imem.verify_symbols(symbols(source), wrong)
        with self.assertRaises(ValueError):
            imem.linked_strip("")
        for doc in (dict(strip_backing="missing"), dict(strip_backing="scheduled"),
                    dict(strip_backing="scheduled", strip_zhash="bad"),
                    dict(strip_zhash=pages.STRIP_ZHASH)):
            with self.assertRaises(ValueError):
                pages.strip_choice(doc)

    def test_rebind(self):
        desc = json.loads((imem.HERE/"development/v6/description_v8.json").read_text())
        epochs = tuple(imem.deployed_epochs(desc))
        original = pages.replay(epochs, 63)
        original.update(epochs=epochs, q4s_backing="qi", q4s_zhash=pages.Q4S_ARTIFACTS["qi"][1])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/"program.json"
            source.write_text(json.dumps(original))
            link = root/"link.nm"
            link.write_text(symbols("scheduled"))
            path = planned_session.rebind(source, desc, link, root, head_strip="scheduled")
            selected = imem.load(path, desc)
            self.assertEqual((selected.strip_backing, selected.q4s_backing), ("scheduled", "qi"))
            doc = json.loads(path.read_text())
            self.assertEqual(doc["drains"], original["drains"])
            self.assertEqual([p["size"] for p in doc["pages"] if p["id"]=="strip"], [1720])
            for v, ref in zip(doc["visits"], original["visits"], strict=True):
                self.assertEqual((v["id"], v["load"]), (ref["id"], ref["load"]))
                if v["id"] == "strip" and v["load"]:
                    self.assertGreater(v["ticks"], ref["ticks"])
                else:
                    self.assertEqual(v["ticks"], ref["ticks"])
            strip = next(v for v in doc["visits"] if v["id"] == "strip")
            for field in ("pc", "backing", "ticks"):
                strip[field] += 8
                source.write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    imem.load(source, desc)
                strip[field] -= 8
            doc["binding_backings"]["strip"][1] = "0x800033a0"
            source.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                imem.load(source, desc)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
