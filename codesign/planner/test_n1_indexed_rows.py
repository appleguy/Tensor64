"""Indexed N1 sector bounds and the shared guest's padded PI subrange."""
import unittest

from codesign.planner.n1_full_host import plan_row, solve_wave
from codesign.planner.n1_host_graph import marker
from codesign.tick_e2e import joint_guest as jg, joint_residency as jr, model_description as md
from codesign.tick_e2e.event_ir import Event, Graph


class IndexedRowTest(unittest.TestCase):
    model = {"schema": "tick-model-v1", "image": "fixture", "architecture": "n1",
             "layers": 1, "experts": 1, "top_k": 1}

    def plan(self, demand, extent=1024):
        return plan_row(self.model, 0, demand, extent, 9, (4096, 4608),
                        (1024, 2048), solve_wave)

    def test_nonzero_offset_and_padding_in_partial_final_sector(self):
        fields, actions, trace = self.plan((0, 8, 578, 66))
        self.assertEqual(fields, (0, 8, 1, 1, 4096, 66, 1024, 72, 66))
        self.assertEqual([action[1] for action in actions],
                         ["SD_ISSUE", "SD_READY", "PI_ISSUE", "PI_JOIN_RESTORE",
                          "USE", "RELEASE"])
        self.assertEqual(trace, ["SD,0,1,512,1,4096", "ROW_PI,0,4162,1024,72",
                                 "ROW_USE,0,578,66", "ROW_RELEASE,0,1024,72"])

    def test_reject_invalid_row_extents(self):
        cases = [((0, 8, 512, 66), 1024), ((0, 8, 578, 66), 1023),
                 ((0, 9, 644, 66), 1024), ((0, 0, 0, 0), 1024)]
        for demand, extent in cases:
            with self.subTest(demand=demand, extent=extent), self.assertRaises(ValueError):
                self.plan(demand, extent)

    def test_t2_four_sector_aligned_tables_share_a_landing(self):
        for pi_bytes, ownership_bytes in ((512, 512), (72, 80)):
            with self.subTest(pi_bytes=pi_bytes):
                self.check_t2_wave(pi_bytes, ownership_bytes)

    def check_t2_wave(self, pi_bytes, ownership_bytes):
        model = {"schema": "tick-model-v1", "image": "t2-fixture", "architecture": "t2",
                 "routing": "dense", "layers": 4, "experts": 0, "top_k": 0}
        row_count, valid = 1 << 20, 68
        bank_sectors = (row_count + 6) // 7
        cart, ram = (4096, 4608), (1024, 1024 + ownership_bytes)
        whole_sector = pi_bytes == 512
        identity = "t2.lexical.fixture"
        events = [Event("entry", "boundary", (), (), identity),
                  Event("known", "hash_ready", ("entry",), (), identity)]
        packets, prices, services, bindings = [], {}, {}, {}
        for bank, row in enumerate((0, 6, (1 << 19) + 3, row_count - 1)):
            local_lba, cell = divmod(row, 7)
            offset = cell * valid
            if not whole_sector:
                fields, _, _ = plan_row(model, bank, (4, row, local_lba * 512 + offset, valid),
                                        bank_sectors * 512, row_count, cart, ram, solve_wave)
                self.assertEqual(fields, (4, row, local_lba, 1, cart[0], offset, ram[0], pi_bytes, valid))
            lba = bank * bank_sectors + local_lba
            key, user = f"bank{bank}", f"consume{bank}"
            # The sector transfer exposes the whole page, then the consumer selects its row.
            band = jr.Band(key, model["image"], 3, None, key, row, lba * 512, lba,
                           1, pi_bytes, 512 if whole_sector else valid,
                           pi_offset=0 if whole_sector else offset)
            packets.append(md.Packet(key, band, 0, (user,), "known"))
            events.append(Event(user, "lexical_accumulate", (events[-1].id,), ("cpu",),
                                identity, user))
            prices[user] = marker(1)
            services[key] = (marker(1), marker(1), marker(1))
            bindings[user] = {"row_offset": offset if whole_sector else 0, "row_bytes": valid}
        events.append(Event("done", "boundary", (events[-1].id,), (), identity))
        workload, requests = md.bind(model, identity, Graph(tuple(events), complete=True),
                                     packets, prices=prices, services=services, bindings=bindings)
        # The fixture dedicates the entire line-rounded window to this landing.
        # Only the PI payload is written, and the padding begins before another
        # aligned landing could start.
        grants = {"cart": jr.Grant((cart,), align=512, guard_before=0, guard_after=0),
                  "rdram": jr.Grant((ram,), align=16, guard_before=0, guard_after=0)}
        wave = jg.Wave(workload, requests, grants, (), jr.Policy(mode="fixed"), frozenset(),
                       {packet.key: marker(1) for packet in packets}, known=("known",))
        plan, actions = solve_wave(wave)
        self.assertEqual(plan.traffic.sd_calls, 4)
        self.assertEqual(plan.traffic.sd_bytes, 2048)
        self.assertEqual(plan.traffic.pi_calls, 4)
        self.assertEqual(plan.traffic.pi_bytes, 4 * pi_bytes)
        self.assertEqual(sum(b["row_bytes"] for b in bindings.values()), 272)
        for binding in bindings.values():
            self.assertLessEqual(binding["row_offset"] + binding["row_bytes"], pi_bytes)
        self.assertEqual([action[1] for action in actions],
                         ["SD_ISSUE", "SD_READY", "PI_ISSUE", "PI_JOIN_RESTORE",
                          "USE", "RELEASE"] * 4)


if __name__ == "__main__":
    unittest.main()
