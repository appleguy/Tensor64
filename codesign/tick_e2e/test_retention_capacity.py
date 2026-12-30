from dataclasses import replace
import unittest

from codesign.tick_e2e.joint_residency import Grant
from codesign.tick_e2e.retention_capacity import (
    Candidate, MediaCharge, RollingReservation, plan_capacity,
)


def solve(rows, grant, **options):
    return plan_capacity(rows, grant, acquire="cold.publish", release="final.release", **options)


class RetentionCapacityTests(unittest.TestCase):
    def test_b50_byte_choices(self):
        matrices = tuple(
            tuple(Candidate(f"{layer}.{role}.{row}", size, size, calls_avoided_per_use=1,
                            cold=MediaCharge(1, size, 1, size)) for row in range(count))
            for layer in range(12)
            for role, count, size in (("k", 4, 28672), ("q", 12, 28672),
                                      ("o", 12, 28672), ("v", 4, 52224))
        )
        rows = tuple(row for matrix in matrices for row in matrix)
        groups = tuple(tuple(row.id for row in matrix) for matrix in matrices)
        for capacity, band_bytes, matrix_bytes in (
            (128*1024, 114688, 114688), (512*1024, 522240, 458752),
            (1024*1024, 1046528, 1044480),
        ):
            grant = Grant(((0x80450000, 0x80450000+capacity),), align=64)
            self.assertEqual(solve(rows, grant).savings, band_bytes)
            self.assertEqual(solve(rows, grant, groups=groups).savings, matrix_bytes)
        grant = Grant(((0x80450000, 0x80450000+512*1024),), align=64)
        roll = (RollingReservation("next", 52224),)
        result = solve(rows, grant, rolling=roll)
        self.assertEqual((result.savings, result.calls_avoided), (470016, 9))
        self.assertEqual(result.selected_cold_charge, MediaCharge(9, 470016, 9, 470016))

    def test_unlike_shape_exact_tail_and_relocated_base(self):
        rows = (
            Candidate("x", 19, 3, uses=3, calls_avoided_per_use=1, cold=MediaCharge(pi_calls=1, pi_bytes=19)),
            Candidate("y", 13, 4, uses=2, calls_avoided_per_use=1, cold=MediaCharge(pi_calls=1, pi_bytes=13)),
            Candidate("other", 22, 12, calls_avoided_per_use=1),
        )
        options = dict(groups=(("x", "y"),), rolling=(RollingReservation("stage", 11),))
        grant = Grant(((3, 63),), align=8, guard_before=3, guard_after=2)
        plan = solve(rows, grant, **options)
        self.assertEqual(plan.savings, 17)
        self.assertEqual(plan.calls_avoided, 5)
        self.assertEqual(plan.selected_cold_charge, MediaCharge(pi_calls=2, pi_bytes=32))
        self.assertEqual(plan.guarded_high_water, 63)
        self.assertEqual(plan.retained[0].guarded_range, (21, 45))
        self.assertEqual(plan.retained[1].guarded_range, (45, 63))
        self.assertEqual(plan.rolling[0].guarded_range, (5, 21))
        shifted = solve(rows, replace(grant, windows=((4099, 4159),)), **options)
        for source, target in zip((*plan.retained, *plan.rolling), (*shifted.retained, *shifted.rolling)):
            self.assertEqual(target.address, source.address+4096)
            self.assertEqual(target.guarded_range, tuple(x+4096 for x in source.guarded_range))
        short = solve(rows, replace(grant, windows=((3, 62),)), **options)
        self.assertEqual(short.savings, 12)

    def test_primary_savings_then_avoided_calls(self):
        grant = Grant(((16, 40),), align=8, guard_before=0, guard_after=0)
        rows = (Candidate("one", 24, 12, calls_avoided_per_use=1),
                Candidate("two", 24, 6, uses=2, calls_avoided_per_use=1))
        self.assertEqual(solve(rows, grant).retained[0].id, "two")
        with self.assertRaisesRegex(ValueError, "rolling reservations do not fit"):
            solve(rows, grant, rolling=(RollingReservation("oversize", 25),))
