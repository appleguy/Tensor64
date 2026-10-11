#!/usr/bin/env python3
"""Write isolated, non-executing matched challenger job specifications.

No trainer is launched and no active queue is changed. JSON configs can be
passed to train_t64cs.py --arch by an external scheduler after approval.
"""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.t64_quality.architecture_pareto import candidates,evaluate

SELECTED=('baseline_hybrid','kv_shared','kv_shared_mqa','kv_shared_mqa_top1','kv_shared_mqa_route_layer','kv_shared_mqa_loops2')
ARCH_KEYS=('n_kv_heads','kv_share_loops','top_k','route_mode','loops')

def build_jobs(steps=10000,batch=32,seq=256,seed=1996):
    if min(steps,batch,seq)<1:raise ValueError('invalid training dimensions')
    configs=candidates(); jobs=[]
    for name in SELECTED:
        cfg=configs[name];arch={k:getattr(cfg,k) for k in ARCH_KEYS}
        estimate=evaluate(cfg,ctx=2048)
        jobs.append({'name':name,'arch':arch,'steps':steps,'batch_size':batch,'seq_len':seq,'seed':seed,'tokens':steps*batch*seq,'eval_context_target':2048,'analytical_estimate':{k:estimate[k] for k in ('bytes_per_token','kv_bytes_per_token','bus_bound_tok_s','rdram_inventory_margin_bytes')},'status':'PREPARED_NOT_LAUNCHED'})
    return jobs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    payload={'purpose':'MATCHED_ARCHITECTURE_PILOTS','execution':'NONE','preconditions':['Existing WRX80 and Mac Pro queues finished or separately scheduled resource available','Use same frozen training tokens and tokenizer across all runs','Compare checkpoint quality and hardware estimates, not pilot training loss alone','Never overwrite baseline or active run directories'],'jobs':build_jobs()}
    payload['manifest_sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    print('Prepared',len(payload['jobs']),'jobs without launching training:',args.output)
if __name__=='__main__':main()
