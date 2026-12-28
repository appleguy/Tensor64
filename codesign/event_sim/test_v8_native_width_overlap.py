import unittest

from .v8_native_buffers import Call
from .v8_native_combined import Transfer
from .v8_native_rdram import Policy
from .v8_native_width_overlap import GroupChain, Terms, batches, sd_price


def costs(n):
    return dict(publish_cache=10, fast_arm=7, pi_issue=3, pi_wait=n,
                fast_restore=8, tag_release=2)


def fixture(sizes, slots=800):
    calls, clocks = [], {}
    sector = 100
    for i, size in enumerate(sizes):
        pi = costs(size)
        calls.append(Call(i, sector, size, 128, slots, "within" if i else None,
                          ((40, 100+size, sum(pi.values()), size),)))
        clocks[size] = [{"charges": {"fast": pi}}]
        sector += size
    return calls, clocks


class WidthOverlapTests(unittest.TestCase):
    def test_wider_first_ready_requires_both_card_runs_and_cuts_pi(self):
        calls, clocks = fixture([220, 150, 120])
        trace = []
        chain = GroupChain(calls, clocks, {}, 0, Policy(check=0, reserve=0),
                           "wire256", Terms(seam=11), {}, 1, trace=trace)
        row = chain.run()
        self.assertEqual((row["sd_commands"], row["cmd18"], row["pi_seams"]), (1, 2, 1))
        self.assertEqual(row["seam_fee"], 11)
        self.assertEqual(row["first_ready_added"], 470)
        self.assertEqual([r[0] for r in trace if r[1] == "sd_confirm"], [830])
        self.assertEqual([r[2] for r in trace if r[1] == "pi_join_restore"], [0, 1, 2])

    def test_cold_pin_and_hits_are_not_merged(self):
        calls, _ = fixture([150, 25, 100, 20])
        got = list(batches(calls, {1: Transfer(), 2: Transfer(True)}, "tails128"))
        self.assertEqual([g.indexes for g in got], [(0,), (1,), (3,)])

    def test_separate_sd_submit_and_card_savings(self):
        rows = ((40, 200), (50, 150))
        self.assertEqual(sd_price(rows, 1, Terms(100, 10)), (50, 250))
        self.assertEqual(sd_price(rows, 2, Terms(100, 10)), (50, 350))
        self.assertEqual(sd_price(rows, 1, Terms(100, 10, setup_shared=False)), (100, 250))

    def test_second_slot_cannot_reuse_group_at_first_pi_join(self):
        calls, clocks = fixture([180, 25, 180, 25, 200])
        trace = []
        chain = GroupChain(calls, clocks, {}, 0, Policy(check=0, reserve=0),
                           "tails128", Terms(), {}, 1, trace=trace)
        chain.run()
        last_join = next(t for t, e, i in trace if e == "pi_join_restore" and i == 1)
        third_issue = next(t for t, e, i in trace if e == "sd_issue" and i == 4)
        self.assertGreater(third_issue, last_join)

    def test_local_pi_leaves_resident_payload_synchronous(self):
        calls, clocks = fixture([180, 25], slots=4000)
        resident = {1: Transfer(True)}
        args = (calls, clocks, {}, 0, Policy(check=1, reserve=0), "unmerged", Terms(), resident, 2)
        unbounded = GroupChain(*args).run()
        local = GroupChain(*args, local_pi=True).run()
        self.assertEqual(local["pi_hidden"], 0)
        self.assertEqual(unbounded["pi_hidden"], 25)
