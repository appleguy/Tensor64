"""Synthetic strict G3 capture acceptance tests, no physical console required."""
from __future__ import annotations
import struct
import unittest
import zlib
from scripts.verify_grouped_stream_physical import (
    MAGIC,DONE,IMAGE_BYTES,TOTAL_BYTES,TOTAL_READS,GROUP_BYTES,
    read_crc_checked_payload,verify_events
)
BUILD_ID="t64rom1:0123456789abcdef01234567"
CLOCK_HZ=46875000
TICKS=(37650257,37651574)

def synthetic_lines():
    out=[
        "META,rom_build_id="+BUILD_ID,
        "META,hardware_profile_capture=runtime_registers_v2,dom1_lat=64,dom1_pwd=18,dom1_pgs=7,dom1_rls=3",
        ("T64BENCH,GROUP_STREAM_SETUP,model=G3,groups=2,layers_per_group=2,"
         "recurrent_passes=3,group_bytes=4227072,asset_bytes=16777216,"
         "base=b00318a0,memory_expanded=1,read_only=1"),
        ("T64BENCH,GROUP_STREAM_MEMORY,requested_group_bytes=4227072,"
         "contiguous_group_allocation_success=1,slab_count=2,"
         "slab_bytes_each=131072,combined_resident_group_plus_readback_slabs_fit=1,"
         "deployed_group_plus_prefetch_layout_verified=0"),
        "T64BENCH,GROUP_STREAM_MEM256,enabled=0",
    ]
    for g in range(2):
        h=("3f208935","39dda2b4")[g]
        for pass_index in range(3):
            out.append(f"T64BENCH,GROUP_STREAM_REUSE,group={g},pass={pass_index},resident_hash={h},expected_hash={h},extra_pi_reads=0,status=passed")
        out.append(f"T64BENCH,GROUP_STREAM_GROUP,group={g},bytes={GROUP_BYTES},pi_issue_completion_ticks={TICKS[g]},sample_checksum={h},distinct_weight_group=1,status=passed")
    for g in range(2):
        h=("40d5d10b","087ded9c")[g]
        out.append(f"T64BENCH,GROUP_STREAM_REPEAT,group={g},first={h},second={h},status=passed")
    total_ticks=sum(TICKS)
    milli=(TOTAL_BYTES*CLOCK_HZ*1000)//total_ticks//1000000
    out.append(f"T64BENCH,GROUP_STREAM_TOTAL,model=G3,distinct_groups=2,resident_recurrent_passes_only_modeled=3,bytes={TOTAL_BYTES},pi_ticks={total_ticks},reads={TOTAL_READS},rate_millidecimalMBps={milli},signature=5a74926c,physical_pi_only=1,no_attention_rsp_cpu_or_kv=1,no_generated_tokens_per_second_claim=1,status=passed")
    out += ["STATUS,grouped_stream_probe,passed","T64BENCH,GROUPED_STREAM_DONE,1"]
    return out

def image_for(text):
    raw=text.encode()
    hdr=MAGIC+struct.pack(">6I",len(raw),zlib.crc32(raw)&0xffffffff,DONE,2,CLOCK_HZ,2)
    return (hdr+raw).ljust(IMAGE_BYTES,b"\x00")

class StrictAcceptance(unittest.TestCase):
    def test_crc_done_and_full_event_geometry(self):
        lines=synthetic_lines()
        s,header=read_crc_checked_payload(image_for("\n".join(lines)+"\n"))
        self.assertEqual(header["sram_state"],"DONE")
        d=verify_events(s,BUILD_ID,CLOCK_HZ)
        self.assertTrue(d["both_distinct_groups_verified"])
        self.assertEqual(d["physical_pi_read_count"],66)
        self.assertEqual(d["observed_dom1_pi_register_profile"],"64/18/7/3")
        self.assertFalse(d["native_generated_tokens_per_second_verified"])
    def test_corrupted_crc_rejected(self):
        b=bytearray(image_for("\n".join(synthetic_lines())+"\n"))
        b[50] ^= 1
        with self.assertRaisesRegex(ValueError,"CRC32"):
            read_crc_checked_payload(bytes(b))
    def test_build_id_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError,"build-ID"):
            verify_events("\n".join(synthetic_lines())+"\n",BUILD_ID[:-1]+"x",CLOCK_HZ)
    def test_missing_resident_reuse_rejected(self):
        lines=[r for r in synthetic_lines() if "REUSE,group=1,pass=2" not in r]
        with self.assertRaisesRegex(ValueError,"expected exactly 6 records"):
            verify_events("\n".join(lines)+"\n",BUILD_ID,CLOCK_HZ)
    def test_forged_rate_rejected(self):
        lines=[r.replace("rate_millidecimalMBps=5262","rate_millidecimalMBps=20000") for r in synthetic_lines()]
        with self.assertRaisesRegex(ValueError,"MB/s arithmetic"):
            verify_events("\n".join(lines)+"\n",BUILD_ID,CLOCK_HZ)
    def test_mem256_required_has_exact_geometry(self):
        rows=synthetic_lines()
        rows=[r if not r.startswith("T64BENCH,GROUP_STREAM_MEM256,") else (
            "T64BENCH,GROUP_STREAM_MEM256,ctx=256,hot_kv_bytes=262144,"
            "prefetch_layer_bytes=2113536,resident_meta_bytes=28672,"
            "activation_scratch_bytes=65536,group_bytes=4227072,"
            "two_dma_slabs_bytes=262144,simultaneous_allocations_success=1,"
            "full_decoder_with_attention_verified=0,status=passed") for r in rows]
        d=verify_events("\n".join(rows)+"\n",BUILD_ID,CLOCK_HZ,required_memory256=True)
        self.assertTrue(d["256_token_hot_KV_plus_prefetch_simultaneously_allocated"])
        with self.assertRaisesRegex(ValueError,"MEM256 capture"):
            verify_events("\n".join(rows)+"\n",BUILD_ID,CLOCK_HZ,required_memory256=False)
        bad=[r.replace("prefetch_layer_bytes=2113536","prefetch_layer_bytes=2000000") for r in rows]
        with self.assertRaisesRegex(ValueError,"256-token"):
            verify_events("\n".join(bad)+"\n",BUILD_ID,CLOCK_HZ,required_memory256=True)
    def test_reduced_prefetch_allocation_is_explicit_and_fail_closed(self):
        rows=synthetic_lines()
        rows=[r if not r.startswith("T64BENCH,GROUP_STREAM_MEM256,") else (
            "T64BENCH,GROUP_STREAM_MEM256,ctx=256,hot_kv_bytes=262144,"
            "prefetch_layer_bytes=262144,resident_meta_bytes=28672,"
            "activation_scratch_bytes=65536,group_bytes=4227072,"
            "small_prefetch_is_allocation_only=1,"
            "two_dma_slabs_bytes=262144,simultaneous_allocations_success=1,"
            "full_decoder_with_attention_verified=0,status=passed") for r in rows]
        payload="\n".join(rows)+"\n"
        report=verify_events(payload,BUILD_ID,CLOCK_HZ,
                             required_memory256=True,required_prefetch_bytes=262144)
        self.assertEqual(report["prefetch_reserved_bytes"],262144)
        self.assertFalse(report["prefetch_actual_tiled_transfer_verified"])
        with self.assertRaisesRegex(ValueError,"256-token grouped"):
            verify_events(payload,BUILD_ID,CLOCK_HZ,
                          required_memory256=True,required_prefetch_bytes=2113536)
        with self.assertRaisesRegex(ValueError,"prefetch allocation profile"):
            verify_events(payload,BUILD_ID,CLOCK_HZ,
                          required_memory256=True,required_prefetch_bytes=333333)
    def test_group_PI_SP_requires_real_guarded_rows(self):
        with self.assertRaisesRegex(ValueError,"group-context physical PI\+SP"):
            verify_events("\n".join(synthetic_lines())+"\n",BUILD_ID,CLOCK_HZ,
                          required_pi_sp=True)
    def test_RSP_compute_requires_real_Q16_rows(self):
        with self.assertRaisesRegex(ValueError,"RSP compute requires grouped PI\+SP"):
            verify_events("\n".join(synthetic_lines())+"\n",BUILD_ID,CLOCK_HZ,
                          required_rsp_compute=True)
    def test_full_INT4_requires_256KV_true_and_full_samples(self):
        with self.assertRaisesRegex(ValueError,"requires 256 hot KV"):
            verify_events("\n".join(synthetic_lines())+"\n",BUILD_ID,CLOCK_HZ,
                          required_full_int4=True)
    def test_physical_heap_sampling_requires_all_four_checkpoints(self):
        with self.assertRaisesRegex(ValueError,"exactly 4 records"):
            verify_events("\n".join(synthetic_lines())+"\n",BUILD_ID,CLOCK_HZ,
                          required_heap_samples=True)
    def test_requested_optimized_pi_must_be_proven(self):
        with self.assertRaisesRegex(ValueError,"DOM1 registers differ"):
            verify_events("\n".join(synthetic_lines())+"\n",BUILD_ID,CLOCK_HZ,expected_pi_profile="5/7/15/1")
if __name__=="__main__":
    unittest.main()
