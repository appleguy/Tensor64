#!/usr/bin/env python3
"""Analytic, NOT hardware-measured, N64 architecture frontier with explicit constraints."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, footprint_report

RDRAM_BYTES=8*1024*1024
CART_BYTES=64*1024*1024
RUNTIME_ITEMS_BYTES = dict(static_elf_proxy=202*1024, runtime_stacks_proxy=128*1024, text_framebuffer=320*240*2, activation_proxy=123*1024, tokenizer_index_proxy=16*1024)
SAFETY_HEADROOM_BYTES=512*1024
RUNTIME_RESERVE_BYTES=sum(RUNTIME_ITEMS_BYTES.values())+SAFETY_HEADROOM_BYTES

def candidates():
    base=T64CSConfig()
    return {
        'baseline_hybrid':base,
        'kv_shared':replace(base,kv_share_loops=True),
        'kv_shared_mqa':replace(base,kv_share_loops=True,n_kv_heads=1),
        'kv_shared_mqa_vocab4096':replace(base,kv_share_loops=True,n_kv_heads=1,vocab_size=4096),
        'kv_shared_mqa_top1':replace(base,kv_share_loops=True,n_kv_heads=1,top_k=1),
        'kv_shared_mqa_route_layer':replace(base,kv_share_loops=True,n_kv_heads=1,route_mode='per_layer'),
        'kv_shared_mqa_no_engram':replace(base,kv_share_loops=True,n_kv_heads=1,use_engram=False),
        'kv_shared_mqa_loops2':replace(base,kv_share_loops=True,n_kv_heads=1,loops=2),
        'kv_shared_mqa_loops4':replace(base,kv_share_loops=True,n_kv_heads=1,loops=4),
        'dense5_streamed':replace(base,n_physical_layers=5,loops=1,use_moe=False,use_engram=False,shared_ffn_hidden=1408,core_resident=False),
    }

def evaluate(cfg,ctx=1024):
    f=footprint_report(cfg,ctx=ctx)
    r=f['rdram']; pi=f['pi_stream']; comp=f['compute']
    # This is a lower-bound inventory, NOT proof of feasible physical allocation.
    counted=r['resident_weights_bytes']+r['core_stream_double_buffer_bytes']+r['expert_double_buffer_bytes']+ctx*r['kv_bytes_per_token_int8']+RUNTIME_RESERVE_BYTES
    return {'configuration':f['config'],'rdram_inventory_bytes':counted,'rdram_inventory_margin_bytes':RDRAM_BYTES-counted,'cart_sdram_bytes':f['cart_sdram_bytes'],'bytes_per_token':pi['bytes_per_token'],'bus_bound_tok_s':pi['bus_bound_tok_s'],'estimated_current_kernel_tok_s':comp['est_tok_s_current_kernels'],'kv_bytes_per_token':r['kv_bytes_per_token_int8'],'head_bytes_per_token':pi['head_bytes_per_token'],'expert_loads_per_token':pi['expert_loads_per_token'],'passes_inventory_constraints':counted<=RDRAM_BYTES and f['cart_sdram_bytes']<=CART_BYTES}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ctx',type=int,default=1024)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.ctx<1:ap.error('ctx must be positive')
    rows={name:evaluate(cfg,args.ctx) for name,cfg in candidates().items()}
    report={'classification':'ANALYTIC_ONLY_NOT_N64_MEASURED','context_tokens':args.ctx,'rdram_bytes':RDRAM_BYTES,'cart_sdram_limit_bytes':CART_BYTES,'runtime_reserve_hypothesis_bytes':RUNTIME_RESERVE_BYTES,'runtime_items_hypothesis_bytes':RUNTIME_ITEMS_BYTES,'safety_headroom_bytes':SAFETY_HEADROOM_BYTES,'caveats':['No tokenizer quality adjustment for reduced vocab','No trained quality estimates for variants','No framebuffer/arena map verification','Compute/PI overlap and actual DMA stalls unverified','Route-per-layer expert reuse may not reflect actual physical caching'],'candidates':rows}
    output=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(output)
    else:print(output)
if __name__=='__main__':main()
