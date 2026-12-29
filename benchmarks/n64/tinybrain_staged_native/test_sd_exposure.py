"""Run the real wait observer under the existing host LIST and fault model."""
from pathlib import Path
import unittest

from joint_observe import instrument_controller
import test_roll
from test_roll_session import SESSION, SPLIT

HERE = Path(__file__).resolve().parent


class Exposure(unittest.TestCase):
    def exercise(self, program, *, expected, rolling, singles, fast=False, draining=False):
        # Only the completion schedule changes between mock controller runs.
        split = program is SPLIT
        if fast:
            program = program.replace("++polls==3", "++polls==1")
        if draining:
            program = program.replace("++head;\n            polls=0;",
                "++head;\n            polls=0;\n"
                "            return V8R_ON|((head&63)<<16)|(tail&63)|V8R_BUSY;")
        counters = (HERE / "joint_sd_exposure.inc").read_text()
        declarations = """
#define V8C_ROLL_EXPOSURE 1
#define TAG "TBDS"
#undef debugf
#define debugf(...) ((void)0)
static unsigned phase_index=1, owner=5, clocks[5][11];
"""
        hook = '#include "v8_image_c_roll.h"'
        self.assertIn(hook, program)
        controller = (HERE.parent / "tinybrain/v8_image_c_roll.h").read_text()
        program = program.replace(hook, instrument_controller(controller) + "\n" + counters)
        checks = """
            assert(jsd[1][5][1][FIRST].n == ROLLING);
            assert(jsd[1][5][0][FIRST].n == SINGLES);
            assert(jsd[1][5][2][FIRST].n == SPLITS);
            assert(jsd[1][5][1][FIRST].ticks == v8c_roll.wait);
            assert(jsd[1][5][0][FIRST].ticks + jsd[1][5][2][FIRST].ticks == v8c_roll.serial_wait);
            jsd_report(2);
        """
        checks = checks.replace("FIRST", str(expected)).replace("ROLLING", str(rolling))
        checks = checks.replace("SINGLES", str(singles)).replace("SPLITS", str(70 if split else 0))
        self.assertIn("assert(!fault);", program)
        program = program.replace("assert(!fault);", "assert(!fault);" + checks)
        test_roll.TestRoll.run_model(self, declarations + program)

    def test_pending_then_complete(self):
        self.exercise(SESSION, expected=1, rolling=144, singles=4)

    def test_already_ready(self):
        self.exercise(SESSION, expected=0, rolling=144, singles=4, fast=True)

    def test_split_drain(self):
        self.exercise(SPLIT, expected=2, rolling=0, singles=0, fast=True, draining=True)


class Wire(unittest.TestCase):
    def test_full_session(self):
        import plan_observation as obs
        from test_plan_observation import sample

        rows = sample().splitlines()
        for i, row in enumerate(rows):
            if row.startswith("TBDS,RPI,"):
                early = 26 * (int(row.split("busy_join=")[1].split(",")[0]) // 28)
                rows[i] = (row.replace("early=0", f"early={early}")
                           .replace("busy_use=0", f"busy_use={early}")
                           .replace("busy_release=0", f"busy_release={early}")
                           .replace("ready_before_use=0", "ready_before_use=1"))
        base = obs.validate(rows, rom_zhash=obs.BOTH_ROM)
        records = []
        for i, p in enumerate(base["phases"]):
            seq = base["session_edges"][i]["posted"]

            def group(op, path, first, n, sectors, ticks, length):
                nonlocal seq
                records.append(f"TBDS,SDWAIT,i={i},op={op},path={path},first={first},"
                               f"n={n},sectors={sectors},ticks={ticks},peak={ticks},"
                               f"seq={seq},lba=12345,len={length},ge10ms=0")
                seq += n

            if not i:
                group(0, 0, 0, 2, 3, 20, 2)
                continue
            group(0, 0, 0, 1, 2, 8 if i == 1 else 10, 2)
            if i == 1:
                group(3, 2, 2, 692, 32305664//512, 1, 128)
            else:
                group(5, 0, 1, 1, 1, 1, 1)
            group(5, 1, 1, p["ring"]["posted"], p["ring"]["bytes"]//512, 9, 56)
            if i == 1:
                group(5, 2, 1, 896, 23724032//512, 1, 56)
                group(9, 0, 1, 1, 1, 1, 1)
        at = rows.index("TBDS,PLAN_DONE,events=17")
        raw = "\n".join(rows[:at]+records+rows[at:])

        def decode(data, pin=obs.SDWAIT_ROM):
            return obs.validate(data, fixture=obs.SDWAIT_FIXTURE, rom_zhash=pin)

        result = decode(raw)
        self.assertEqual(result["phases"][1]["sd_waits"][1]["initial"], "draining")
        self.assertEqual(result["phases"][3]["sd_waits"][-1]["operator"], "gate")
        for broken in (raw.replace(records[0]+"\n", ""), raw.replace("ticks=20,peak=20", "ticks=19,peak=19"),
                       raw.replace("ge10ms=0", "ge10ms=1", 1), raw.replace("sectors=3,", "sectors=4,", 1),
                       raw.replace(records[0], records[0]+"\n"+records[0])):
            with self.assertRaises(ValueError):
                decode(broken)
        with self.assertRaises(ValueError):
            decode(raw, obs.BOTH_ROM)
