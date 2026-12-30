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

    def test_cpu_fold_binding(self):
        base = 0x80004000
        symbols = {"tb_pk_project": (base, 12), "tb_pk_value_fold.constprop.0": (base+12, 4),
                   "tb_pk_value_parts": (base+16, 1024)}
        jal = (0x0c000000 | (((base+12) >> 2) & 0x03ffffff)).to_bytes(4, "big")
        text = {".text": (base, 16, jal + bytes(12))}
        self.assertEqual(pages.linked_fold(text, symbols), (base+16, base+1040))
        self.assertIsNone(pages.linked_fold(text, {"tb_pk_project": (base, 12)}))
        with self.assertRaisesRegex(ValueError, "no V fold call"):
            pages.linked_fold({".text": (base, 16, bytes(12) + jal)}, symbols)
        with self.assertRaisesRegex(ValueError, "moved"):
            pages.linked_fold(text, symbols, (base+32, base+1056))
        with self.assertRaisesRegex(ValueError, "overlap"):
            pages.linked_fold(text, dict(symbols, adjacent=(base+1036, 8)))

    def test_planned_value(self):
        desc = json.loads((imem.HERE/"development/v6/description_v8.json").read_text())
        epochs = tuple(imem.deployed_epochs(desc))
        plan = dict(pages.replay(epochs, 63), epochs=epochs)
        folder = imem.HERE.parent / "tinybrain_packed_kernels"
        kernel, embed = folder/"packed_kernels.c", folder/"embed.S"
        with TemporaryDirectory() as out:
            source = Path(out)/"program.json"
            for choice in (None, pages.V_STOCK, pages.V_PAIRED, pages.V_FOLD):
                doc = plan if choice is None else dict(plan, v_kernel=choice)
                source.write_text(json.dumps({"program": doc}))
                binding = imem.load(source, desc)
                self.assertEqual(binding.v_kernel, choice)
                self.assertEqual(binding.pages[6], "q8")
                resized = planned_session.resize_program(desc, doc, "scheduled", "qw")
                self.assertEqual(resized.get("v_kernel"), choice)
                code = imem.value_unit(kernel, kernel.read_text(), binding)
                image = imem.value_unit(embed, embed.read_text(), binding)
                self.assertEqual(pages.V_PAIR_BIN in image, choice in (pages.V_PAIRED, pages.V_FOLD))
                self.assertEqual("tb_pk_value_parts" in code, choice == pages.V_FOLD)
                if choice == pages.V_FOLD:
                    self.assertNotIn("static void fold_q8(", code)
                    with self.assertRaisesRegex(ValueError, "assembled value_pair"):
                        imem.assemble_value(lambda *a, **k: "wrong", out, "/sdk", binding)
            for choice in ("unsupported", None):
                source.write_text(json.dumps(dict(plan, v_kernel=choice)))
                with self.assertRaisesRegex(ValueError, "unknown A12 V"):
                    imem.load(source, desc)
            source.write_text(json.dumps(dict(plan, v_kernel=pages.V_FOLD)))
            desc["attention"][0]["v"]["lookup_role"] = 6
            with self.assertRaisesRegex(ValueError, "deployed A12"):
                imem.load(source, desc)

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
