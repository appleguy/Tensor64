"""Real, full-T75 RSP clock evidence is a conditional command envelope only."""
from __future__ import annotations

from pathlib import Path
import unittest

from .certify_trace import PROFILES,audit_coverage
from .full_expansion import expand_all
from .g3_recipe import compile_g3_reference
from .physical_rsp_command_pricing import DEFAULT,verified_command_sample,apply_rsp_command_envelope,_allocate
from .service_catalog import price_graph
from .study_unpriced_pricing import price_new_services
from .physical_cpu_pricing import price_measured_cpu

CPU_SOURCE=Path("/Volumes/NVM/Tensor64-Private/working/"
                "b-7bk-lever8-v2-20261112-174528/MERGED_TICK_PRICE_INPUTS.json")


class RspCommandPhysicalTest(unittest.TestCase):
    def test_integer_envelope_preserves_physical_mean_without_stacking(self):
        self.assertEqual(_allocate(11,[1,1,1]),[4,4,3])
        self.assertEqual(sum(_allocate(3751,[2]*16)),3751)
        with self.assertRaisesRegex(ValueError,"bad"):
            _allocate(-3,[1,1])
        with self.assertRaisesRegex(ValueError,"bad"):
            _allocate(100,[0,1])

    def test_verified_source_modifies_existing_conditional_not_resource_residue(self):
        if not DEFAULT.is_file() or not CPU_SOURCE.is_file():
            self.skipTest("physical RSP/CPU inputs not mounted")
        doc,digest,p=verified_command_sample(DEFAULT)
        self.assertEqual(len(doc["samples"]),32)
        self.assertEqual(p["samples_by_kind"],{"K":16,"V":16})
        self.assertEqual(p["target_command_wall_cp0_ticks"],{"K":3751,"V":4043})
        self.assertEqual(p["stamp_minus_null_ms"],-0.003618)
        self.assertFalse(p["price_certificate_valid"])
        g=expand_all(compile_g3_reference(),overlap=True)
        cat=price_graph(g,**PROFILES)
        candidates,_,_=price_new_services(g,cat.prices,"upper")
        candidates,_=price_measured_cpu(g,candidates,CPU_SOURCE)
        old=audit_coverage(g,cat.prices,candidates)
        priced,note=apply_rsp_command_envelope(g,candidates,DEFAULT)
        newer=audit_coverage(g,cat.prices,priced)
        # a04f3a41 catalog-prices 261 G3 events (-261) while the physical merge no
        # longer supplies 160 ordered_softmax_quant candidates (+160): 2152-261+160.
        self.assertEqual(old["remaining_unpriced"],2051)
        self.assertEqual(newer["remaining_unpriced"],old["remaining_unpriced"])
        # 19910 - 160: the ordered_softmax_quant candidates now come from the
        # catalog (a04f3a41), not from the physical CPU merge.
        self.assertEqual(newer["candidate_priced"],19750)
        self.assertEqual(len(newer["graph_omissions"]),9)
        self.assertFalse(newer["certificate_valid"])
        self.assertEqual(note["command_instances"],{"K":320,"V":320})
        self.assertEqual(note["replaced_existing_conditional_rsp_chunks"],{"K":5120,"V":2560})
        self.assertEqual(note["newly_covered_unpriced_events"],0)
        self.assertIsNone(note["rsp_device_exclusive_ms"])
        self.assertFalse(note["physically_exclusive_rsp_or_sp_dma_priced"])


if __name__=="__main__":unittest.main()
