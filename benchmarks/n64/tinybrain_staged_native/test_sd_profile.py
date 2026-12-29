"""Replay the planned and split register models under both LIST profiles."""
from pathlib import Path
import json
import tempfile
import sys
import unittest

HOME = Path(__file__).resolve().parent
N64 = HOME.parent
sys.path[:0] = map(str, (N64/"tinybrain", N64.parents[1]))
import test_roll
from test_roll_session import SESSION, SPLIT

PLAN = "#define V8C_ROLL_PLANNED 1\n" + SESSION
CACHE = "#define TEST_SPLIT_CACHE 1\n" + SPLIT

class Profiles(unittest.TestCase):
    def replay(self, model, fast, echo="0x80400000u"):
        if fast:
            model = "#define V8C_ROLL_STEP5R2_PHASE4 1\n" + model.replace(
                "v==0x5353", "v==0x5d415353u").replace("return V8R_ON|((head&63)",
                f"return ({echo})|((head&63)")
        assert model.count('#include "v8_image_c_roll.h"') == 1
        test_roll.TestRoll.run_model(self, model)

    def test_session_selection(self):
        import os
        import joint_session_v8 as session
        base = HOME / "development/v6"
        source = base / "token_session.json"
        doc = json.loads((base / "description_v8.json").read_text())
        with tempfile.TemporaryDirectory(dir=os.environ.get("T64_TEST_DIR", HOME)) as tmp:
            dest = Path(tmp)
            for default in (None, "ordinary"):
                self.assertEqual(session.select_receive(source, doc, dest, default), source)
            with self.assertRaises(ValueError):
                session.select_receive(source, doc, dest, "unavailable")
            selected = session.select_receive(source, doc, dest, session.FAST_SD)
            self.assertEqual(session.load(selected, doc)["sd_receive"], session.FAST_SD)
            reset_dir = dest / "ordinary"
            reset_dir.mkdir()
            restored = session.select_receive(selected, doc, reset_dir, "ordinary")
            self.assertEqual(session.load(restored, doc), session.load(source, doc))
            unsupported = json.loads(source.read_text())
            unsupported["selected"] = unsupported["control"]
            batch = dest / "batch.json"
            batch.write_text(json.dumps(unsupported))
            with self.assertRaises(ValueError):
                session.select_receive(batch, doc, dest, session.FAST_SD)

    def test_profiles(self):
        for name, model in (("planned", PLAN), ("split", SPLIT), ("cache", CACHE)):
            for fast in (False, True):
                with self.subTest(name=name, fast=fast):
                    self.replay(model, fast)

    def test_generated_reader(self):
        from unittest.mock import patch
        import joint_session_v8 as session
        import joint_observe
        import test_cache_binding as binding

        load = session.load

        def fast_selection(path, description):
            plan = json.loads(path.read_text())
            plan["selected"]["sd_receive"] = session.FAST_SD
            with patch.object(Path, "read_text", return_value=json.dumps(plan)):
                return load(path, description)

        flag = "#define V8C_ROLL_STEP5R2_PHASE4 1\n"
        with patch.object(session, "load", fast_selection):
            fast = binding.emit(True, observed=True)
        base = binding.emit(True, observed=True)
        self.assertEqual(fast.count(flag), 1)
        self.assertTrue(fast.replace(flag, "") == base)
        self.assertLess(fast.index(flag), fast.index("#if defined(V8C_ROLL_STEP5R2_PHASE4)"))
        # host_model extracts js_step but omits the observer declarations.
        self.assertIn(joint_observe._COUNTERS, fast)
        self.replay(joint_observe._COUNTERS + binding.host_model(fast), True)

    def test_rate_custody(self):
        cases = [
            ("V8R_ON", "0", 251, "!tail && !c.armed && !stops"),
            ("tail ? V8R_ON : 0x80400000u", "0", 252, "tail==1 && !c.armed && !stops"),
            ("tail==64 ? 0x80800000u : 0x80400000u", "0", 252, "tail==64 && !stops"),
            ("0x80400000u", "stops ? 0x00400000u : 0", 257, "stops==1 && mode==0x5b06"),
        ]
        for echo, off, reason, where in cases:
            with self.subTest(echo=echo, off=off):
                case = PLAN.split("int main(void)")[0].replace("if (!on) return 0;", f"if (!on) return {off};")
                case += """
int main(void) {
    irq=pi_irq=0; tuple=V8C_BOOT; tick=0xffffe000;
    c=(struct v8_image_c){.active=true,.acquired=true};
    int reason=setjmp(failed);
    if (!reason) run();
    assert(reason==%d && %s);
    assert(v8c_roll.owner==&c && !c.quiesced && c.acquired);
}
""" % (reason, where)
                self.replay(case, True, echo)

if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
