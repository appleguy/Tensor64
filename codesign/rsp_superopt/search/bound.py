"""Replayable weighted-path lower bound within rsp_equiv's static proof domain."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from codesign.rsp_superopt.verify import incumbent, dependencies
from codesign.rsp_superopt.verify.machine import decode, VF
from codesign.rsp_superopt.search.search import expanded_target


def lower_bound(t, repeat):
    graph = dependencies(t)
    ops = [decode(w) for w in t.words]
    vu = [op.op in VF for op in ops]
    distance = [1]*len(ops)
    trace = [None]*len(ops)
    for edge in graph['edges']:
        a,b = edge['from'],edge['to']
        weight = int(vu[a]==vu[b])
        reason = 'same-unit issue exclusion' if weight else 'source order'
        for resource in edge['resources']:
            latency = 0
            if resource.startswith('RAW:v'):
                latency = 4
            elif resource.startswith('RAW:g'):
                latency = 3 if ops[a].op in {'lhu','lw','mfc2','cfc2'} else 1
            elif resource.startswith(('RAW:ACC:','RAW:VCO:','RAW:VCC:','RAW:VCE:','WAW:v')):
                latency = 1
            if latency>weight:
                weight,reason = latency,resource
        if distance[b]<distance[a]+weight:
            distance[b] = distance[a]+weight
            trace[b] = {'from':a,'to':b,'weight':weight,'reason':reason,'resources':edge['resources']}
    j = distance.index(max(distance))
    path = []
    while trace[j] is not None:
        path.append(trace[j])
        j = trace[j]['from']
    path.reverse()
    counts = graph['counts']
    return {'critical_path_cycles_per_group':max(distance),'groups_per_tile':repeat,
            'critical_path_cycles_per_tile':max(distance)*repeat+repeat-1,
            'SU_issue_bound':counts['SU']*repeat,'VU_issue_bound':counts['VU']*repeat,
            'unit_latency_path_instructions':graph['critical_path_instructions']*repeat,
            'witness':path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--export',required=True)
    ap.add_argument('--out',required=True)
    a = ap.parse_args()
    report = json.loads(Path(a.export).read_text())
    bounds = {}
    for u in (1,2,4):
        bound = lower_bound(expanded_target(incumbent(),u),4//u)
        build = report['builds']['baseline' if u==1 else f'unroll{u}']
        bound['whole_overlay_link_pass'] = build['exit_code']==0
        bound['imem_bytes'] = build.get('imem_bytes')
        bound['max_ares_cycle_reduction_pct'] = 100*(823-bound['critical_path_cycles_per_tile'])/823
        bounds[str(u)] = bound
    result = {'schema':'rsp-weighted-bound/v1','baseline_ares_cycles':823,'bounds':bounds,
              'proof_domain':'Dependency-preserving permutations and global bijective register renames admitted by rsp_equiv; fixed two-command overlay; bounded unroll 1/2/4.',
              'argument':'Every dependency edge imposes its recorded minimum issue-cycle separation. Longest-path weights lower-bound completion. Branch/delay fences serialize groups; taken backedges add one cycle. Whole-overlay links exclude unroll 2/4 under 4096-byte IMEM.',
              'limits':['Ares-profile timing rules, not a physical-console theorem.',
                        'Not a lower bound for arbitrary arithmetic rewrites, local SSA renaming, cross-branch modulo scheduling, or a redesigned/split overlay.',
                        'The verifier baseline unit-latency bound alone is 736 cycles/tile and leaves over 5%; the tighter result uses mandatory interlock latencies.']}
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({u:{k:v for k,v in b.items() if k!='witness'} for u,b in bounds.items()}))


if __name__ == '__main__':
    main()
