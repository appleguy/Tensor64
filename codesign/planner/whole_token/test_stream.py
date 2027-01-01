import unittest
from stream import joins


class StreamTest(unittest.TestCase):
    def test_only_a_ready_contiguous_full_read_can_join(self):
        self.assertTrue(joins(100, 2, 100, 2, 89, 100, 10))
        self.assertFalse(joins(100, 2, 100, 2, 90, 100, 10))
        self.assertFalse(joins(100, 2, 101, 2, 89, 100, 10))
        self.assertFalse(joins(100, 2, 100, 1, 89, 100, 10))

    def test_page_lease_can_block_a_contiguous_post(self):
        import plan
        blocks = [dict(name=str(i), home="card", bytes=1024, cpu=0, rsp=5, sd_sector=100+i*2)
                  for i in range(2)]
        description = dict(sd_clock_mhz=100, stages=[dict(op="pair", pre_cpu=0, pre_rsp=0, blocks=blocks)],
                           ram_fixed=[], cart_fixed=[])
        machine = dict(pi=dict(min_start_us=10), sd=dict(join_lead_us=0, short_skip_us=20,
            short_skip_sectors=512, clocks={"100": dict(rate_MBps=20, fixed_us=30, jump_us=0)}))
        plan.configure(description, machine)
        two_pages = plan.run((2, 1, 2, "first", 0), True)[4]
        one_page = plan.run((2, 1, 1, "first", 0), True)[4]
        self.assertTrue(two_pages[1]["joined"])
        self.assertFalse(one_page[1]["joined"])
        self.assertGreaterEqual(one_page[1]["posted"], one_page[0]["released"])
