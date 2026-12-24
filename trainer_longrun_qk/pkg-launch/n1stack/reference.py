"""Compare full-size graph bindings against a trusted N1 trainer on one packed CPU row."""
from __future__ import annotations
from pathlib import Path
import argparse
import hashlib
import importlib
import json
import os
import sys
import tomllib

from .graph import arm_of, render
from .manifest import verify_sources


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _case(all_live):
    if all_live:
        return [0] * 128, list(range(128)), 128, 127
    return [0] * 55 + [1] * 68 + [-1] * 5, list(range(55)) + list(range(68)) + [0] * 5, 123, 121


def compare(study, raw, trainer_l1, *, tile=16, gradients=False):
    """Run the original packed-row comparison."""
    return _compare(study, raw, trainer_l1, tile=tile, gradients=gradients, all_live=False)


def compare_all_live(study, raw, trainer_l1, *, tile=16):
    """Run an all-live full-context comparison with backward enabled."""
    return _compare(study, raw, trainer_l1, tile=tile, gradients=True, all_live=True)


def _compare(study, raw, trainer_l1, *, tile, gradients, all_live):
    """Use stock CPU operators and compare ordered routes at every site."""
    arm = arm_of(raw)
    settings = tomllib.loads(study.read_text())
    if any(name=='l1' or name.startswith('l1.') for name in sys.modules):
        raise RuntimeError("Use a fresh process for each arm to pin the trainer configuration")
    for name in tuple(os.environ):
        if name.startswith('T64_'):
            del os.environ[name]
    os.environ.update(settings['env'], **settings['arms'][arm]['env'])
    os.environ.update(T64_CONTEXT='128',T64_TILE=str(tile),TORCH_COMPILE_DISABLE='1',
                      KERAS_BACKEND='torch',OMP_NUM_THREADS='2')
    # Only the tile height changes on CPU. Layer dimensions and all routing remain intact.
    if tile <= 1 or trainer_l1.name!='l1' or not (trainer_l1/'model.py').is_file():
        raise ValueError('Supply the pinned l1 package and a stock tile height >1')
    source_pins=verify_sources(trainer_l1)
    sys.path.insert(0, str(trainer_l1.resolve().parent))
    import torch
    from .blocks import executable
    torch.set_num_threads(2)
    m=importlib.import_module('l1.model')
    if Path(m.__file__).resolve() != trainer_l1.resolve()/'model.py':
        raise RuntimeError("Wrong trainer implementation")
    torch.manual_seed(settings['seed'])
    base=m.R1(gqa=True,grouped=True,backend='torch').eval()
    size=sum(p.numel() for p in base.parameters())
    if size!=388797440+2560*(arm=='passbias'):
        raise ValueError(f"Unexpected full model size {size}")
    # A nonzero pass bias and disjoint ranking preferences make broken variants observable.
    with torch.no_grad():
        if arm=='passbias':
            base.pass_bias[0,:,0:32]=8
            base.pass_bias[1,:,32:64]=8
        if arm=='keep8':
            base.route_offset[:5,:32]=2
            base.route_offset[5:10,32:64]=2
            base.route_offset[10:,64:96]=2
    ids=torch.arange(128).mul(43).add(5).remainder(2048)[None]
    segments, positions, live_count, target_count = _case(all_live)
    segment=torch.tensor([segments])
    position=torch.tensor([positions])
    valid=(segment[:,1:] == segment[:,:-1]) & (segment[:,1:] >= 0)
    if int((segment >= 0).sum()) != live_count or int(valid.sum()) != target_count:
        raise ValueError("Unexpected live tokens or within-document next-token targets")
    def gradient_record():
        records={}
        touched=None
        for name,param in base.named_parameters():
            grad=param.grad
            if grad is None:
                raise ValueError(f"{name} did not receive a gradient")
            if grad.is_sparse:
                grad=grad.coalesce()
                if param is not base.engram.rows.weight or grad._nnz() == 0:
                    raise ValueError(f"Unexpected sparse update to {name}")
                touched=grad._nnz()
                records[name+'.indices']=digest(grad.indices().contiguous().numpy().tobytes())
                grad=grad.values()
            if not torch.isfinite(grad).all():
                raise ValueError(f"Nonfinite gradient for {name}")
            if name.endswith('router.weight') or name in ('pass_bias','engram.rows.weight'):
                if not torch.count_nonzero(grad):
                    raise ValueError(f"Missing gradient signal for {name}")
            records[name]=digest(grad.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        if not touched:
            raise ValueError('Engram gradient must be sparse')
        return records,touched
    def run(net):
        net.train(gradients)
        base.zero_grad(set_to_none=True)
        base.keep_fwd=0
        base.keep_mass.zero_()
        base.route_log=[]
        with torch.set_grad_enabled(gradients),torch.autocast("cpu",dtype=torch.bfloat16):
            logits,loads=net(ids,segment,position)
        record=None
        if gradients:
            # Only score adjacent positions in the same document. This isolates
            # the model backward from optimizer, teacher and distributed policy.
            loss=torch.nn.functional.cross_entropy(logits[:,:-1][valid],ids[:,1:][valid])
            loss.backward()
            record=gradient_record()
            base.zero_grad(set_to_none=True)
        logits=logits.detach()
        if len(base.route_log)!=15 or base.keep_fwd!=1:
            raise ValueError("All visits must report and the forward counter increments once")
        trace=torch.stack([record[2] for record in base.route_log])
        if trace.shape!=(15,live_count,32) or loads.shape!=(15,256) or logits.shape!=(1,128,2048):
            raise ValueError("Missing route, token, or output")
        if not torch.isfinite(logits).all() or not torch.all(loads.sum(1)==live_count*32):
            raise ValueError('Invalid counts or logits')
        if arm=='keep8' and not (torch.equal(trace[5:10,:,:8],trace[:5,:,:8]) and
                                 torch.equal(trace[10:,:,:8],trace[:5,:,:8])):
            raise ValueError('Lost first-visit anchors')
        if torch.any(trace.sort(-1).values.diff(dim=-1)==0):
            raise ValueError('Duplicate expert ID')
        if [(v,k) for v,k,*_ in base.route_log]!=[divmod(i,5) for i in range(15)]:
            raise ValueError("Wrong route diagnostic order")
        entropy,margin=(torch.stack([r[j] for r in base.route_log]) for j in (3,4))
        return (logits,loads,trace,base.keep_mass.clone(),entropy,margin),record
    expected,expected_grad=run(base)
    hashes={}
    for engine in ('fx','keras'):
        actual,actual_grad=run(executable(raw,base,engine))
        if actual_grad!=expected_grad:
            changed=[k for k,v in expected_grad[0].items() if actual_grad[0].get(k)!=v]
            raise ValueError(f'{arm} {engine} gradient mismatch in {len(changed)} tensors: {changed[:4]}')
        for name,left,right in zip(('logits','counts','ordered_experts','retained_mass','entropy','margin'),expected,actual):
            if left.dtype!=right.dtype or not torch.equal(left,right):
                raise ValueError(f'{arm} {engine} mismatch: {name}, max_abs={float((left.float()-right.float()).abs().max())}')
            hashes[name]=digest(left.contiguous().numpy().tobytes())
    backward=None
    if gradients:
        records,touched=expected_grad
        backward=dict(targets=int(valid.sum()),parameters=len(list(base.parameters())),
                      touched_rows=touched, gradient_sha=digest(json.dumps(records,sort_keys=True).encode()))
    result = dict(arm=arm, graph_sha=digest(raw.encode()), torch=str(torch.__version__),
                reference=source_pins,
                parameters=size,sites=15,routes=15*live_count*32,tile=tile,mask=[55,68,5],
                engines=['reference','fx','keras'],equal_hashes=hashes,backward=backward,
                evidence="CPU BF16 on seeded weights and a constructed packed row. No optimizer step or performance claim.")
    if all_live:
        result.update(case='all_live', live_tokens=live_count, target_count=target_count,
                      mask=[128, 0], evidence='CPU BF16 on seeded weights and a constructed all-live row. No optimizer step or performance claim.')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm',choices=['ctrl','passbias','keep8'])
    p.add_argument('--study',type=Path,default=Path('study.toml'))
    p.add_argument('--l1',required=True,type=Path)
    p.add_argument('--graph',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--gradients',action='store_true')
    p.add_argument('--all-live',action='store_true',help='compare an unpadded 128-token row; requires --gradients')
    args=p.parse_args()
    if args.all_live and not args.gradients:
        p.error('--all-live requires --gradients')
    os.environ.update(KERAS_BACKEND='torch',TORCH_COMPILE_DISABLE='1')
    raw=args.graph.read_text() if args.graph else render(args.arm)
    if arm_of(raw)!=args.arm:raise ValueError("Graph and requested arm disagree")
    result=compare_all_live(args.study,raw,args.l1) if args.all_live else compare(args.study,raw,args.l1,gradients=args.gradients)
    body=json.dumps(result,allow_nan=False,indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        args.out.write_text(body+'\n')
    if args.all_live:
        print('all_live', args.arm, 'live_tokens', result['live_tokens'], 'targets', result['target_count'], 'routes', result['routes'], 'backward', result['backward'])
    else:
        print(args.arm,result['parameters'],result['routes'],'ordered IDs, logits, counts and retained mass agree',result['backward'])

if __name__=='__main__':
    main()
