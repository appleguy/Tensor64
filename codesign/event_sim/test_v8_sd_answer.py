import unittest

from .v8_sd_answer import Request, Sectors, chunk_count, projection, union_length


class SectorReaderTest(unittest.TestCase):
    def test_driver_chunks_restart_per_callback(self):
        hist = {1: 3, 16: 2, 17: 1, 203: 1}
        self.assertEqual(chunk_count(hist,16),20)
        self.assertEqual(chunk_count(hist,256),7)

    def test_misaligned_landing_bounces_at_sixteen_sectors(self):
        calls = list(Sectors().read(Request("init", "directory", 3, 20*512)))
        self.assertEqual(calls, [("partial",0,1,509), ("bounce",1,16,8192),
                                 ("bounce",17,3,1536), ("partial",20,1,3)])

    def test_direct_read_does_not_replace_partial_cache(self):
        disk = Sectors()
        self.assertEqual(list(disk.read(Request("init","x",3,6))),[("partial",0,1,6)])
        self.assertEqual(list(disk.read(Request("init","x",512,512))),[("direct",1,1,512)])
        self.assertEqual(list(disk.read(Request("init","x",21,7))),[("partial_hit",0,0,7)])

    def test_split_projection_keeps_boundary_sector_without_refetch(self):
        rows = list(projection("decode","head",224,256,630,128*630))
        (first, first_payload), (second,second_payload) = rows
        self.assertEqual(first.offset+first.size,second.offset)
        self.assertEqual(first_payload[1],second_payload[0])
        self.assertEqual(first.size+second.size,158*2*512)
        self.assertEqual(union_length([(0,1),(0,512),(800,900)]),612)
