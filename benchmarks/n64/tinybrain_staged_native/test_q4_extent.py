"""Exercise linked code size changes from the real developer bundle."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joint_imem_v8 as imem
import linked_pages_v8 as pages
import planned_session
import planner_build
import planner_producer as producer
import rebind_link


class Extent(unittest.TestCase):
    @unittest.skipUnless(os.getenv("T64_Q4_PAIR"), "optional linked QI/Q4W comparison")
    def test_measured_scout_reproduces_console_plan(self):
        base = Path(os.environ["T64_Q4_PAIR"]).resolve()
        source = base/"imem-pair-a/solve/bundle.json"
        pair = base/"q4w-bind-20261230"
        table = producer.read(pair/"comparison.json")
        actual = base/"console-q4s-20261230/qw-bound/bundle.json"
        def contents(bundle):
            for key, path in producer.read(bundle)["inputs"].items():
                src = bundle.parent/path
                data = producer.read(src) if src.suffix == ".json" else src.read_text()
                if key in ("imem-plan", "mixed-issue-plan"):
                    for name in ("linked", "scope", "rebound_from"):
                        data.pop(name, None)
                yield key, data
        with TemporaryDirectory(dir=imem.HERE) as folder:
            root = Path(folder)
            scout = rebind_link.scout(source, root/"scout", "auto", comparison=table)
            plan = rebind_link.bind(scout, pair/"final.nm", root/"linked")
            self.assertEqual(dict(contents(plan)), dict(contents(actual)))
            table["context"]["route_cpu"] = "stock"
            with self.assertRaisesRegex(ValueError, "different workload"):
                rebind_link.scout(source, root/"bad", "auto", comparison=table)

            with self.assertRaisesRegex(ValueError, "requires the Q4W"):
                rebind_link.scout(source, root/"q6d-on-qi", q6_down=True)
            self.assertFalse((root/"q6d-on-qi").exists())
            q6d = rebind_link.scout(scout, root/"q6d", q6_down=True)
            summary, _ = planner_build.options(q6d)
            self.assertEqual(summary["q6_down_backing"], "scheduled")
            with self.assertRaisesRegex(ValueError, "requires the Q4W"):
                rebind_link.scout(q6d, root/"q6d-away-from-qw", "qi")
            self.assertFalse((root/"q6d-away-from-qw").exists())

    def test_charge_only_misses_and_require_new_link(self):
        dev = imem.HERE/"development/v6"
        bundle = dev/"bundle.json"
        inputs = json.loads(bundle.read_text())["inputs"]
        source = dev/inputs["imem-plan"]
        desc = json.loads((dev/inputs["model-description"]).read_text())
        old = producer.read(source)
        old = old.get("program", old)
        with TemporaryDirectory(dir=imem.HERE) as folder:
            root = Path(folder)
            result = rebind_link.scout(bundle, root/"scout", "qw")
            summary, _ = planner_build.options(result)
            self.assertEqual((summary["status"], summary["q4s_upload_bytes"]), ("REUSED", 1376))
            self.assertIsNone(summary["q4s_kernel_ticks"])
            plan = result.parent/producer.read(result)["inputs"]["imem-plan"]
            doc = producer.read(plan)
            self.assertEqual(doc["drains"], old["drains"])
            self.assertNotIn("binding_backings", doc)
            self.assertNotIn("inclusive_q4_ticks", doc)
            loads = 0
            for a,b in zip(old["visits"], doc["visits"], strict=True):
                self.assertNotIn("backing", b)
                if b["load"] and b["id"] == "q4s":
                    self.assertGreater(b["ticks"], a["ticks"])
                    loads += 1
                else:
                    self.assertEqual(b["ticks"], a["ticks"])
            self.assertGreater(loads, 0)
            strip = pages.strip_choice(doc)
            def symbols(variant):
                for i,(name,(size,*_)) in enumerate(pages.images(strip, variant).items()):
                    base = 0x80004000 + 4096*i
                    yield f"{base:x} R tb_pk_{name}_start"
                    yield f"{base+size:x} R tb_pk_{name}_end"
            link = root/"symbols.nm"
            link.write_text("\n".join(symbols("qi")))
            with self.assertRaisesRegex(ValueError, "q4s"):
                planned_session.rebind(plan, desc, link, root)
            link.write_text("\n".join(symbols("qw")))
            selected = planned_session.rebind(plan, desc, link, root, head_strip="auto")
            lo,hi,pc = imem.load(selected,desc).link["q4s"]
            self.assertEqual((int(hi,16)-int(lo,16),int(pc,16)), (1376,0))
            (root/"fresh").mkdir()
            fresh = planned_session.rebind(source, desc, link, root/"fresh",
                                           head_strip="auto", q4s="qw")
            self.assertEqual(producer.read(fresh)["visits"], producer.read(selected)["visits"])
            self.assertNotIn("rebound_from", producer.read(fresh))
            with self.assertRaisesRegex(ValueError, "different Q4S extent"):
                producer._q4s_plan(source, {"q4s_backing":"qw"}, root)

    def test_q6_down_scout_rejects_stock_and_wrong_role(self):
        descfile = imem.HERE/"development/v6/description_v8.json"
        desc = producer.read(descfile)
        program = dict(q6_down_backing="scheduled", strip_backing="scheduled",
                       strip_zhash=pages.STRIP_ZHASH, q4s_backing="qw",
                       q4s_zhash=pages.Q4S_ARTIFACTS["qw"][1])
        self.assertEqual(pages.q6_down_choice(program, desc), "scheduled")
        with self.assertRaisesRegex(ValueError, "unknown Q6"):
            pages.q6_down_choice(dict(program, q6_down_backing="qw"), desc)
        with self.assertRaisesRegex(ValueError, "scheduled strip"):
            pages.q6_down_choice(dict(program, strip_backing="stock", strip_zhash=None), desc)
        with self.assertRaisesRegex(ValueError, "requires the Q4W"):
            pages.q6_down_choice(dict(program, q4s_backing="qi",
                                      q4s_zhash=pages.Q4S_ARTIFACTS["qi"][1]), desc)
        desc["expert_layers"][0]["roles"]["down"]["lookup_role"] = 6
        with self.assertRaisesRegex(ValueError, "role 7"):
            pages.q6_down_choice(program, desc)

    def test_no_implicit_consumer_or_digest_change(self):
        with self.assertRaisesRegex(ValueError, "hash"):
            pages.q4s_choice({"q4s_backing":"qw"})
        with self.assertRaisesRegex(ValueError, "all Q4"):
            pages.replay([(("q", 1),)], 1, q4s="qw")
        with self.assertRaisesRegex(ValueError, "hash"):
            pages.q4s_choice(dict(q4s_backing="qw", q4s_zhash=pages.Q4S_ARTIFACTS["qi"][1]))

# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
