"""Small synthetic RDRAM packet checks. No device or planner run."""
from types import SimpleNamespace as NS
from unittest import TestCase

from joint_imem_v8 import Binding
from joint_payload_v8 import geometry
from linked_pages_v8 import dmem
from packet_scales_v6 import packet_scales
from scale_cache import PACKETS


class PacketScales(TestCase):
    abi = geometry(Binding((), None))
    base = 0x80104000

    def bind(self, page, shape, *, base=None, short=0):
        addr = self.base if base is None else base
        band = NS(valid_bytes=shape["valid"], pi_bytes=shape["backing"])
        lease = NS(space="rdram", band=band, address=addr, size=band.pi_bytes,
                   range=(addr-4,addr+band.pi_bytes-short))
        width = shape["cols"]
        return packet_scales(lease, page, width, shape, dmem(page,width), self.abi)

    def test_abi_and_padding(self):
        for page, name, size, count in (("q4","q4",32,24), ("q4s","q4",32,24),
                                         ("q4s","d4",32,16), ("q6","d6",16,16),
                                         ("q8","v",128,24), ("strip","h",16,39),
                                         ("strip","t",16,27)):
            with self.subTest(page=page, name=name):
                shape = PACKETS[name]
                weights, cpu = self.bind(page, shape)
                self.assertEqual(cpu["cpu_read_bytes"], count*size)
                self.assertEqual(len(cpu["cpu_reads"]), count)
                cursor = self.base
                for (src,n), (scale,m) in zip(weights, cpu["cpu_reads"], strict=True):
                    self.assertEqual((src,scale,m), (cursor,cursor+n,size))
                    cursor = scale+m
                self.assertEqual(cursor, self.base+shape["valid"])
                self.assertLessEqual(cursor, self.base+shape["backing"])
        _, tail = self.bind("strip", PACKETS["t"], base=0x80010000)
        self.assertEqual(tail["cpu_reads"][-1], (0x80010000+45344,16))

    def test_access_totals_preserve_repeated_transfers(self):
        from whole_token_v6 import packed_accesses
        tiles, scales = self.bind("strip", PACKETS["t"])
        project = dict(op="project", code=None, constants=(100, 10, 32),
                       weight_tiles=tiles, scale_source=scales,
                       activation_source=dict(dma=((8, 0, 16),)),
                       return_destination=dict(dma=((0, 16, 32),), cpu_reads=((16, 32),)))
        scan = dict(op="scan", code=(0, 4096, 128), constants=None,
                    score_source=dict(dma=(64, 0, 1536)))
        stats = packed_accesses(NS(sp_dma={"a": dict(visits=[project]),
                                           "b": dict(visits=[project, scan])}))
        self.assertEqual(stats["cpu_scale"], dict(intervals=54, bytes=864))
        self.assertEqual(stats["sp_weights"]["bytes"] + stats["cpu_scale"]["bytes"],
                         2 * PACKETS["t"]["valid"])
        self.assertEqual(stats["sp_scores"], dict(intervals=1, bytes=1536))
        self.assertEqual(stats["sp_activation"], dict(intervals=2, bytes=32))
        self.assertEqual(stats["sp_code"]["bytes"], 128)

    def test_reject_malformed_reads_and_short_lease(self):
        t = PACKETS["t"]
        for interval in ([45343,45360], [45344,45359], [45344,45568]):
            bad = dict(t, cpu_reads=[*t["cpu_reads"][:-1],interval])
            with self.assertRaises(ValueError):
                self.bind("strip", bad)
        with self.assertRaises(ValueError):
            self.bind("strip", dict(t,cpu_reads=t["cpu_reads"][:-1]))
        with self.assertRaises(ValueError):
            self.bind("strip", t, short=1)
        with self.assertRaises(ValueError):
            self.bind("q8", PACKETS["q4"])


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
