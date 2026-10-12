#!/usr/bin/env python3
"""Native grouped PI prototype constants versus the actual trained G3 topology."""
import re
from pathlib import Path
import unittest
from experiments.t64_quality.t64cs_hybrid import T64CSConfig,footprint_report

N64=Path(__file__).resolve().parent
def defines():
    raw=(N64/"grouped_stream_probe.c").read_text()
    names=("GSP_GROUPS","GSP_LAYERS_PER_GROUP","GSP_RECURRENT_PASSES",
           "GSP_GROUP_BYTES","GSP_CHUNK")
    out={}
    for k in names:
        m=re.search(r"^#define\s+"+k+r"\s+(\d+)u\s*$",raw,re.M)
        if m is None:raise ValueError("bad fixture constant "+k)
        out[k]=int(m.group(1))
    return out

class GroupedPhysicalGeometryTests(unittest.TestCase):
    def test_physical_fixture_matches_trained_g3(self):
        vals=defines()
        cfg=T64CSConfig(n_groups=2,n_physical_layers=2,loops=3,
                        d_model=512,n_heads=8,n_kv_heads=2,head_dim=64,
                        shared_ffn_hidden=2304,core_resident=False,
                        kv_share_loops=True,use_moe=False,use_engram=False)
        f=footprint_report(cfg)
        self.assertEqual(vals["GSP_GROUPS"],cfg.n_groups)
        self.assertEqual(vals["GSP_LAYERS_PER_GROUP"],cfg.n_physical_layers)
        self.assertEqual(vals["GSP_RECURRENT_PASSES"],cfg.loops)
        self.assertEqual(vals["GSP_GROUP_BYTES"],
                         f["pi_stream"]["core_bytes_per_token"]//cfg.n_groups)
        self.assertLess(vals["GSP_GROUP_BYTES"]*vals["GSP_GROUPS"],16*1024*1024)
        self.assertEqual(vals["GSP_GROUP_BYTES"]%vals["GSP_CHUNK"]%2,0)
    def test_bench_is_pi_only_and_no_generated_tokens_claim(self):
        src=(N64/"grouped_stream_probe.c").read_text()
        self.assertIn("no_generated_tokens_per_second_claim=1",src)
        self.assertIn("no_attention_rsp_cpu_or_kv=1",src)
        self.assertIn("contiguous_group_allocation_success",src)
        self.assertIn("combined_resident_group_plus_readback_slabs_fit",src)
        self.assertIn("T64BENCH,GROUP_STREAM_REUSE",src)
        self.assertIn("extra_pi_reads=0",src)
        self.assertIn("distinct_group_signatures_identical=1",src)
    def test_256_hot_kv_and_prefetch_geometry(self):
        src=(N64/"grouped_stream_probe.c").read_text()
        import re
        def const(name):
            hit=re.search(r"^#define\s+"+name+r"\s+(\d+)u",src,re.M)
            self.assertIsNotNone(hit,name)
            return int(hit.group(1))
        cfg=T64CSConfig(n_groups=2,n_physical_layers=2,loops=3,
                        d_model=512,n_heads=8,n_kv_heads=2,head_dim=64,
                        shared_ffn_hidden=2304,core_resident=False,
                        kv_share_loops=True,use_moe=False,use_engram=False)
        f=footprint_report(cfg)
        self.assertEqual(const("GSP_HOT_KV_BYTES"),f["rdram"]["kv_bytes_ctx256"])
        self.assertEqual(const("GSP_NEXT_LAYER_BYTES"),
                         f["rdram"]["core_stream_double_buffer_bytes"]-defines()["GSP_GROUP_BYTES"])
        self.assertEqual(const("GSP_RESIDENT_META_BYTES"),f["rdram"]["resident_weights_bytes"])
        self.assertEqual(const("GSP_ACTIVATION_BYTES"),65536)

if __name__=="__main__": unittest.main()
