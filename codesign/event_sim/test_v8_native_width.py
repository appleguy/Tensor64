"""Firmware limits and causal callback grouping on small synthetic chains."""
from itertools import product
import unittest

from .test_v8_native_buffers import call
from .v8_native_width import bill, partition


def chain(sizes):
    return [call(i, n=n, sector=sum(sizes[:i])) for i,n in enumerate(sizes)]


class Width(unittest.TestCase):
    def test_command_and_data_are_distinct(self):
        a = bill(chain([204, 204]), 2, "maximal")
        self.assertEqual((a["sc_reads"], a["cmd18"], a["extra_pi"]), (1, 2, 1))
        self.assertEqual(a["before_first_ready_sectors"], 204)
        b = bill(chain([204, 204]), 2, "wire")
        self.assertEqual((b["sc_reads"], b["cmd18"], b["extra_pi"]), (2, 2, 0))

    def test_seam_trade(self):
        a = bill(chain([158,158,157]), 2, "wire")
        self.assertEqual((a["sc_reads"], a["cmd18"], a["extra_pi"]), (1, 2, 1))
        b = bill(chain([158,158,157]), 2, "no_extra_pi")
        self.assertEqual((b["sc_reads"], b["cmd18"], b["extra_pi"]), (3, 3, 0))

    def test_exact_page(self):
        a = bill(chain([204,52,204,52]), 2, "no_extra_pi")
        self.assertEqual((a["sc_reads"], a["cmd18"], a["extra_pi"]), (1, 2, 0))
        self.assertEqual(a["payload_sectors"], 512)
        with self.assertRaises(ValueError):
            list(partition([call(0, n=204),call(1, n=127)], 1, "wire"))

    def test_all_short_partitions(self):
        sizes = [205, 14, 158, 157, 158, 204, 25]
        chains = chain(sizes)
        for pages in [1, 2, 4]:
            costs = []
            for mask in product([0,1], repeat=len(sizes)-1):
                offset = pieces = commands = breaks = 0
                for length, close in zip(sizes, (*mask, 1)):
                    pieces += (offset % 256 + length > 256)
                    offset += length
                    if offset > pages*256:
                        break
                    if close:
                        commands += (offset+255)//256
                        breaks += 1
                        offset = 0
                else:
                    costs.append((commands, pieces, breaks))
            a = bill(chains, pages, "wire")
            self.assertEqual((a["cmd18"],a["extra_pi"],a["sc_reads"]), min(costs))
