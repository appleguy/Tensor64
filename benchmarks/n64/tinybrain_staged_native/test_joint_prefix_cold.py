import json
import re
from types import SimpleNamespace
import unittest

import joint_prefix_cold as prefix
import joint_split_schedule as split
from planner_build import DEFAULT


class ColdExpertPrefixTest(unittest.TestCase):
    def test_checked_split_admits_the_prefix_and_keeps_full_slot_tables(self):
        inputs = json.loads(DEFAULT.read_text())["inputs"]
        waves = json.loads((DEFAULT.parent / inputs["token-waves"]).read_text())
        token = SimpleNamespace(layout=tuple(map(tuple, waves["layout"])), waves=[
            SimpleNamespace(layer=wave["layer"], role=wave["role"]) for wave in waves["waves"]
        ])
        tables = split.load(DEFAULT.parent / inputs["split-schedule"],
                            DEFAULT.parent / inputs["cold-schedule"], token)
        source = (split.HERE / "joint_split_schedule.inc").read_text().replace("/* JS_TABLES */", tables)
        lowered = prefix.apply(source)

        expert_tables = re.findall(r"struct js_chunk js_expert_\d+\[\] = \{\n(.*?)\n\};",
                                   tables, re.DOTALL)
        self.assertEqual(len(expert_tables), 12)
        for table in expert_tables:
            chunks = [(int(first), int(count)) for first, count in re.findall(r"\{(\d+),(\d+),", table)]
            self.assertIn(16, [first + count for first, count in chunks])
            self.assertEqual(sum(count for _, count in chunks), 28)
        self.assertIn(tables, lowered)

        admission = lowered.index("unsigned resident_packets=mr_prefix_count(mr_wave.slot+id);")
        boundary = lowered.index("chunk->first+chunk->count>resident_packets", admission)
        self.assertLess(boundary, lowered.index("if (!chunk->actions) return false;"))
        release = lowered[lowered.index("static bool js_release(void)"):]
        self.assertIn("if (js.wanted+1==js.chunk->count)", release)
        self.assertLess(release.index("if (!js.carts[i].retained)"), release.index("js.chunk=NULL;"))

    def test_dense_only_split_cannot_enable_expert_prefixes(self):
        with self.assertRaisesRegex(ValueError, "checked cold expert split"):
            prefix.apply("#define JS_CARTS 16\n")


if __name__ == "__main__":
    unittest.main()
