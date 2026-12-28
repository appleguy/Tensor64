"""Isolate a change of PC routing decisions under identical c128 clocks.

Only the saved ordered experts change. The supplied affine routes already
include the numerical effects on the next predictions. No emulated timing
is charged here. Independent free sequences are summarized separately.
"""
from argparse import ArgumentParser
from statistics import mean
from io import StringIO
import json

from . import v6_cache_audit as audit
from . import v6_cache_search as search
from . import v6_linked_token as linked
from .v6_trace import read_trace


def inputs(root):
    directory = root.parent/"v6-weight-c128-20261227"
    return dict(observations=linked.observations(root,with_routes=True),
                cache=audit.inputs(root,"v8-matched"),
                native=(directory/"routes/routes.tsv").read_text(),
                affine=(directory/"affine-pc/routes.tsv").read_text())


def controls(arms, reference):
    lhs,rhs = reference[4,"matched"],arms[4,"matched"]
    if list(lhs)!=list(rhs):
        raise ValueError("fold order changed")
    changed = members = groups = positions = 0
    for key in lhs:
        if lhs[key][0].n_input != rhs[key][0].n_input:
            raise ValueError("different prompt budget")
        for step,(a,b) in enumerate(zip(lhs[key],rhs[key],strict=True)):
            if a.input_id!=b.input_id:
                raise ValueError("not a matched input history")
            if step:
                positions += 1
                for x,y in zip(a.layers,b.layers,strict=True):
                    groups += 1
                    changed += x!=y
                    members += set(x)!=set(y)
    return dict(groups=groups,positions=positions,order=changed,members=members)


def evaluate(stream,data,args):
    from codesign.event_sim.checkpoint_replay import replay
    parser=ArgumentParser()
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--mode",choices=("matched","free","both"),default="both")
    options = parser.parse_args(args)
    native,_ = read_trace(StringIO(data.pop("native")))
    affine,_ = read_trace(StringIO(data.pop("affine")))
    result = dict(control=controls(affine,native),runs={})
    cache = data["cache"]
    training = None
    for mode in ("matched","free"):
        if options.mode=="matched" and mode=="free":
            continue
        prompts=list(affine[4,mode].values())
        if any(p[0].n_input+len(p)>128 for p in prompts):
            raise ValueError("prompt and prediction exceed 128")
        run=linked.simulate(None,replay,mixed=cache["layout"],prompts=prompts,
                            detail=False,inputs=data["observations"])
        visits=search.trace(run)
        if mode=="matched":
            training=visits
        if mode=="matched" and options.mode=="free":
            continue
        data_for_policy = dict(cache, positions=visits, training=training,tag=f"v8-affine-{mode}")
        policies=audit.study(data_for_policy,options.workers,False,focus=True)
        control={}
        for case,options_by_id in run["results"].items():
            for mirror in (0,1):
                key=f"wo0_av_exit_head0_p{mirror}"
                wall=options_by_id[key]["positions_ms"]
                control[f"{case}/p{mirror}"]=dict(mean_ms=mean(wall),positions_ms=wall)
        result["runs"][mode]=dict(cache=policies,base=control,
            positions=run["positions"],prefill=[p[0].n_input for p in prompts],
            lengths=[len(p)-1 for p in prompts])
    print(json.dumps(result,allow_nan=False,separators=(",",":")))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.20.5.3
