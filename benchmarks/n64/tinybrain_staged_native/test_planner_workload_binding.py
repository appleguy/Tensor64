"""No SDK, host route traces or solver needed for workload binding tests."""
from contextlib import chdir
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from codesign.event_sim.v8_layer_replay import admit_layer
import description_v8
from head_pi_v8 import calibrate
import planner_workload_binding as wb
from planner_build import check_binding, workload_info
from token_inputs import TokenInputs


class WorkloadBinding(TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve()
        self.doc = wb.read(wb.DEV / "description_v8.json")
        self.services = wb.read(wb.SERVICES)

    def trial(self, workload, **changes):
        path = self.out / "trial.json"
        row = dict(schema="tinybrain-workload-v1", name=workload.name,
                   prompt=workload.prompt, cap=workload.cap)
        path.write_text(json.dumps(dict(row, **changes)))
        return path

    def test_default(self):
        self.assertEqual(wb.resolve(None, self.out), (None, None))
        prompt = self.trial(wb.default_workload())
        self.assertEqual(wb.resolve(prompt, self.out), (None, None))
        self.assertFalse((self.out / "workload-calibration").exists())

    def test_workload_and_source_mismatch(self):
        for changes in (dict(name="b18"), dict(cap=3), dict(prompt=[0, *wb.B10.prompt[1:]]),
                        dict(prompt=[True, *wb.B10.prompt[1:]]), dict(routes=[1])):
            with self.subTest(keys=changes.keys()), self.assertRaises(ValueError):
                wb.resolve(self.trial(wb.B10, **changes), self.out)
        identity = wb.fields(self.services, "schema image workload_info")
        for key in identity:
            bad = self.out / "invalid.json"
            bad.write_text(json.dumps(dict(identity, **{key: None})))
            with patch.object(wb, "SERVICES", bad), self.assertRaises(ValueError):
                wb.resolve(wb.SOURCE, self.out)

    def test_bound_inputs_without_live_demand(self):
        with chdir(wb.HERE.parent / "tinybrain"):
            workload, binding = wb.resolve(Path("../tinybrain_staged_native/development/v6/b10-workload.json"),
                                           self.out)
        self.assertEqual(workload, wb.SOURCE)
        check_binding(workload_info(workload), binding)
        inp = TokenInputs.deployed(self.out, self.out, binding=binding, description=self.doc)
        self.assertEqual(inp.routes, ())
        self.assertIsNone(inp.incumbent)
        with self.assertRaises(ValueError):
            inp.ranked()
        _, jobs = inp.native_sequence(dict(buffer=(0, 0x19a00), scratch=(0, 0x10080)))
        self.assertEqual(len(jobs), 50)
        self.assertEqual(sum(j["pi_bytes"] for j in jobs), 981504)
        self.assertEqual(jobs[0]["file_offset"], 770272)
        head = calibrate(inp.phase, description_v8.head_packets(self.doc))
        self.assertEqual(len(head), 308)
        self.assertEqual(sum(x["transfer"].value for x in head), 18482586)
        rows = inp.physical["phases"][2]["expert_demand_unordered"]
        self.assertEqual(len(rows), 1344)
        self.assertFalse({"used", "pin", "output", "ids", "winner", "rom"} & self.services.keys())
        for down, expected in ((False, 18808832), (True, 11286528)):
            self.assertEqual(sum(r["padded"] for r in rows
                                 if not r["resident"] and (r["role"] == "down") == down), expected)
        for layer in range(self.doc["layers"]):
            slots = dict(positions=[dict(layer=layer, phase=2, position=0, ids=list(range(4)))])
            _, _, requests, *_ = admit_layer(inp.physical, slots, layer, description=self.doc)
            self.assertEqual(len(requests), 112)
            for req in requests:
                sd, count = (21212174, 11286528) if req.band.role == "down" else (38175217, 18808832)
                self.assertEqual(req.sd.value, round(Fraction(sd*req.band.sd_bytes, count)))

    def test_partial_or_impossible_expert_totals(self):
        self.doc["expert_layers"][0]["roles"]["gate"]["padded_bytes"] += 512
        with self.assertRaisesRegex(ValueError, "mixed gate"):
            wb.catalog(self.doc, self.services["expert"])
        self.doc["expert_layers"][0]["roles"]["gate"]["padded_bytes"] -= 512
        for key in ("bypass", "bypass_bytes", "hits", "hit_bytes"):
            counts = dict(self.services["expert"])
            counts[key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                wb.catalog(self.doc, counts)

    def service_pair(self):
        def arm(tag, phase):
            return dict(terminal=f"{tag},END,prompt=25,steps=11,stop=1,bad=0,drain=1,release=1",
                        physical=True, hz=46875000, packed=dict(lba=self.doc["image_lba"]),
                        media=dict(lba=1), ids=dict(prefill=1, t1=99),
                        phases=[None, None, dict(phase, i=2, input=1, output=99)])
        op = dict(wall=8, reader=6, sd=1, pi=1, reads=1, sectors=2)
        fixed = arm("TBJK", dict(self.services["transfer"], resident_expert=dict(self.services["expert"]),
                                operators=dict(self.services["native"], gate=op, down=op, activation=op),
                                rail=dict(join=3), calls=7))
        return fixed, arm("TBF0", self.services["head"])

    def test_reject_mismatched_warm_observations(self):
        for key, field in (("prefill", "input"), ("t1", "output")):
            fixed, head = self.service_pair()
            head["phases"][2][field] += 1
            with self.subTest(internal=field), self.assertRaisesRegex(ValueError, "first warm"):
                wb.aggregate(self.doc, fixed, head)
            head["ids"][key] += 1
            with self.subTest(cross_arm=key), self.assertRaisesRegex(ValueError, "first warm"):
                wb.aggregate(self.doc, fixed, head)

    def test_matched_ids_and_rank_fields_do_not_set_prices(self):
        fixed, head = self.service_pair()
        expected = wb.aggregate(self.doc, fixed, head)
        fixed["phases"][2]["resident_expert"].update(pin=[7], used=[1], hit=[1])
        fixed["phases"][2].update(ranks=[5])
        for arm in (fixed, head):
            arm["ids"].update(prefill=2, t1=44)
            arm["phases"][2].update(input=2, output=44)
        self.assertEqual(wb.aggregate(self.doc, fixed, head), expected)
        with self.assertRaises(ValueError):
            wb.aggregate(self.doc, fixed, dict(head, physical=False))


# Console · GPT-6 · 01a2c69b-581c-7172-99df-a672a4d220cf
