import unittest

from codesign.event_sim.q6_event_dag_v1 import MS, SCHEDULES, expand, plan


class Q6EventDagTest(unittest.TestCase):
    def test_all_candidate_schedules_have_unpriced_eight_command_dags(self):
        for m in MS:
            for schedule in SCHEDULES:
                with self.subTest(m=m, schedule=schedule):
                    events = expand(m, schedule)
                    by_id = {event.id: event for event in events}
                    self.assertEqual(len(by_id), len(events))
                    self.assertEqual(sum(e.kind == "rspq_submit" for e in events), 8)
                    self.assertEqual(sum(e.kind == "rspq_dispatch" for e in events), 8)
                    self.assertEqual(sum(e.kind == "rspq_command_return" for e in events), 8)
                    self.assertEqual(by_id["cpu.wait"].depends_on,
                                     ("cpu.flush", "rsp.return.7"))
                    self.assertIsNone(by_id["cpu.wait"].duration_ticks)

                    pending = set(by_id)
                    completed = set()
                    while pending:
                        ready = {name for name in pending
                                 if all(dep in completed for dep in by_id[name].depends_on)}
                        self.assertTrue(ready, "cycle or missing DAG dependency")
                        completed.update(ready)
                        pending.difference_update(ready)

                    dmas = [event for event in events if event.kind == "sp_dma_issue"]
                    if schedule == "A":
                        self.assertEqual(len(dmas), 19)
                        self.assertEqual(sum(e.size_bytes for e in dmas), 8256 + 1184 * m)
                    elif schedule == "S":
                        self.assertEqual(len(dmas), 16 * m + 3)
                        self.assertEqual(sum(e.size_bytes for e in dmas), 64 + 9376 * m)
                    else:
                        self.assertEqual(len(dmas), 2)
                        self.assertEqual(sum(e.size_bytes for e in dmas), 128 * m)

                    self.assertEqual(sum(e.kind == "q6_compute_group" for e in events),
                                     8 * m if schedule != "N" else 0)
                    self.assertEqual(sum(e.kind == "sp_dma_wait_idle" for e in events), 1)
                    self.assertTrue(all(e.duration_ticks is None for e in events))

    def test_plan_fails_closed_and_names_transferable_evidence_gap(self):
        doc = plan()
        self.assertEqual(doc["status"], "NOT_REGISTERABLE")
        self.assertIs(doc["registration_eligible"], False)
        self.assertIs(doc["no_numeric_prediction"], True)
        coverage = {row["key"]: row["status"] for row in doc["cost_coverage"]}
        self.assertEqual(coverage["sp_dma.service"], "ANCHOR_NOT_TRANSFERABLE")
        self.assertEqual(coverage["q6.compute_group"], "UNPRICED")
        self.assertTrue(doc["calibration_and_heldout"]["must_precede_registration"])
        path = doc["calibration_only_path"]
        self.assertEqual(path["plan"], "codesign/event_sim/q6_calibration_plan_v1.json")
        self.assertEqual(path["prediction"], "codesign/event_sim/q6_calibration_prediction_v1.json")
        self.assertEqual(path["candidate_prediction_remains"], "NOT_REGISTERABLE")
        self.assertEqual(doc["address_binding"]["status"], "BUILD_EXACT_UNCALIBRATED")

    def test_dma_direction_address_formulas_and_output_completion_join(self):
        m = 4
        for schedule in SCHEDULES:
            events = {event.id: event for event in expand(m, schedule)}
            low = events["output.low.issue"]
            high = events["output.high.issue"]
            self.assertEqual((low.direction, low.size_bytes, low.address),
                             ("DMEM_TO_RDRAM", 64 * m, "output_planes_phys24 + 0"))
            self.assertEqual((high.direction, high.size_bytes, high.address),
                             ("DMEM_TO_RDRAM", 64 * m, f"output_planes_phys24 + {64 * m}"))
            self.assertIn("output.low.complete", events["output.wait_idle"].depends_on)
            self.assertIn("output.high.complete", events["output.wait_idle"].depends_on)
            if schedule == "A":
                self.assertEqual(events["g7.weight.issue"].address, "codes_phys24 + 7168")
                self.assertEqual(events["g7.activation.issue"].size_bytes, 128 * m)
                self.assertEqual(events["g7.activation.issue"].address,
                                 "act_groups_phys24 + 7168")
            elif schedule == "S":
                self.assertEqual(events["g7.p3.weight.issue"].address, "codes_phys24 + 7168")
                self.assertEqual(events["g7.p3.activation.issue"].size_bytes, 128)
                self.assertEqual(events["g7.p3.activation.issue"].address,
                                 "act_groups_phys24 + 7552")
            else:
                self.assertFalse(any(event.kind == "sp_dma_issue" and
                                     event.direction == "RDRAM_TO_DMEM" for event in events.values()))


if __name__ == "__main__":
    unittest.main()
