import unittest

from .cart_regions import PAGE, USB, RESUME
from .cart_schedule import InsufficientCartCapacity, StagedRead
from .haidass_buffers import build, geometry, lookup_fence, physical, spill_pieces, whole_slabs
from .resource_dag import Task


class HaidassTest(unittest.TestCase):
    def test_split_fallback_keeps_reader_order_and_rejects_impossible_partition(self):
        layout = dict(image_bytes=USB+1024,projection_bytes=2048,sd_bank_bytes=0,
                      gather_sd_bytes=0,cold_bytes=0,cart_bytes=USB+1024)
        transfers = {k:dict(size=size) for k,size in enumerate((256,512,768,512))}
        fit, changed = whole_slabs(layout,transfers,USB+1024,0)
        self.assertTrue(changed)
        self.assertEqual(fit["high"],[RESUME,RESUME+1024])
        self.assertEqual(fit["low_free"],0)
        self.assertEqual(list(transfers),list(range(4)))
        impossible = {k:dict(size=size) for k,size in enumerate((680,680,688))}
        with self.assertRaisesRegex(InsufficientCartCapacity,"partition"):
            whole_slabs(layout,impossible,USB+1024,0)

    def test_spill_reads_precede_latest_position(self):
        fixed = 4242432
        layout = dict(spill_layers=5, spill_scratch_bytes=135168,
                      spill_pi_read_bytes=670560, spill_pi_write_bytes=5280,
                      image_bytes=fixed+675840+800, projection_bytes=800)
        pieces = spill_pieces(layout,fixed)
        for i,p in enumerate(pieces):
            cursor = fixed+i*135168
            self.assertEqual(sum(n for _,n in p["read"]),134112)
            self.assertEqual(sum(n for _,n in p["write"]),1056)
            for addr,size in p["read"]+p["write"]:
                self.assertEqual(cursor,addr)
                self.assertLessEqual(size,65536)
                self.assertEqual(addr//PAGE,(addr+size-1)//PAGE)
                cursor += size
            self.assertEqual(cursor,fixed+(i+1)*135168)
        base = [Task(f"{i}.spill_{op}",100) for i in range(5) for op in ("read","write")]
        priced,_ = physical(base,layout,{},dict(offsets={}),fixed)
        self.assertEqual(sum(t.ticks-100 for t in priced),
                         76*(sum(len(s["read"])+len(s["write"]) for s in pieces)-20))

    def test_lookup_joins_without_dropping_old_fence(self):
        before = StagedRead("r",512,(("p",8),),("embedding.sd",))
        after, = lookup_fence([Task("doc.row_pi",10)],[before])
        self.assertEqual(after.address_after,("embedding.sd","doc.row_pi"))
        self.assertEqual(before.address_after,("embedding.sd",))

    def test_sector_alignment_and_equal_weight_order(self):
        source = dict(layout=dict(image_bytes=4242268+3*PAGE,gather_sd_bytes=0,streamed_head=False),
                      transfers={str(i):dict(weight="w",size=PAGE,address_ready=None)
                                 for i in range(3)})
        m = build(source,4242432+2*PAGE,2,128,164,0)
        self.assertEqual(m["layout"]["image_bytes"]%512,0)
        self.assertEqual(m["layout"]["sd_bytes"],3*PAGE+512)
        a,_,reads = geometry(m,2)
        b,_,more = geometry(m,3)
        self.assertEqual(reads,more)
        self.assertEqual(b["cart_bytes"]-a["cart_bytes"],PAGE)
        self.assertNotIn("refill",source["transfers"]["0"])
