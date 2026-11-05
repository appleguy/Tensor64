"""Create the compact frontier and T-20/T-24 handoff from saved evidence."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from codesign.rsp_superopt.verify import incumbent
from codesign.rsp_superopt.verify.tiles import tiles
from codesign.rsp_superopt.search.model import Profiler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validation',required=True)
    ap.add_argument('--bound',required=True)
    ap.add_argument('--export',required=True)
    ap.add_argument('--search',action='append',required=True)
    ap.add_argument('--replay',help='Independent replay of the last search lane')
    ap.add_argument('--profile-dir',required=True)
    ap.add_argument('--private-root',required=True)
    ap.add_argument('--dest',required=True)
    a = ap.parse_args()
    dest, private = Path(a.dest),Path(a.private_root)
    validation = json.loads(Path(a.validation).read_text())
    bound = json.loads(Path(a.bound).read_text())
    exported = json.loads(Path(a.export).read_text())
    searches = [json.loads(Path(p).read_text()) for p in a.search]
    if not validation['pass']:
        raise RuntimeError('full verifier corpus did not pass')
    if any(s['source_sha256']!=incumbent().source_sha256 for s in searches):
        raise RuntimeError('source changed since search')
    target = incumbent()
    tile = next(tiles(1996,1))
    baseline,_ = Profiler(Path(a.profile_dir)/'profile.dylib').execute(target,target.words,tile.initial(target.name))
    baseline.pop('pc_rows')
    accepted = sum(s['static_accepted'] for s in searches)
    proposed = sum(s['unique_schedules_including_baseline']-1 for s in searches)
    stats = {'attempts':sum(s['attempts'] for s in searches),'unique_per_lane_sum':proposed,
             'static_passes':accepted,'static_acceptance_rate':accepted/proposed,
             'finalists_full_corpus_passed':len(validation['winners']),
             'note':'Topological generation; per-lane distinct, not globally deduplicated. Full-corpus acceptance is 5/5 finalists, not every screened schedule.'}
    if a.replay:
        replay = json.loads(Path(a.replay).read_text())
        same = ([r['sha256'] for r in searches[-1]['winners']] ==
                [r['sha256'] for r in replay['winners']])
        if not same or searches[-1]['static_accepted']!=replay['static_accepted']:
            raise RuntimeError('seed replay did not reproduce final word orders')
        stats['deterministic_word_replay'] = True
    replay_note = ('An independent 32,000-proposal replay of seed 2306 reproduced all five exact\n'
                   'instruction-word hashes and the static acceptance count.\n\n'
                   if a.replay else '')
    summaries = []
    for row in validation['winners']:
        winner = next(r for r in exported['winners'] if r['winner']==row['winner'])
        winner.update(verified=True,verification_tiles=row['tiles_checked'],profiled_tiles=row['profiled_tiles'],
                      ares=row['ares'],corrected=row['corrected'])
        (dest/'winners'/f'{row["winner"]}.json').write_text(json.dumps(winner,indent=2)+'\n')
        summaries.append({k:v for k,v in row.items() if k not in {'candidate_sha256','source_sha256'}})
    compact = {'schema':'rsp-search-frontier/v1','evidence_class':'HOST + EMULATOR + SIM; UNCLEAN; no physical timing',
               'baseline':baseline,'search':stats,'winners':summaries,
               'lower_bounds':{u:{k:v for k,v in b.items() if k!='witness'} for u,b in bound['bounds'].items()},
               'acceptance_scope':bound['proof_domain'],'libraries_sha256':validation['libraries_sha256']}
    (dest/'summary.json').write_text(json.dumps(compact,indent=2)+'\n')
    table = ['| Schedule | Corrected Pipe cycles | Ares cycles | Ares dual slots | Ares stalls (SU / VU / load-store / branch) | Overlay IMEM |',
             '|---|---:|---:|---:|---|---:|']
    def table_row(name,pipe,ar,imem):
        c = ar['stalls_by_cause']
        return f'| {name} | {pipe} | {ar["cycles"]} | {ar["dual_issue_slots"]} | {c["su_load_raw"]} / {c["vu_raw"]} / {c["load_store_2"]} / {c["branch"]} | {imem} B |'
    table.append(table_row('baseline',searches[0]['baseline']['corrected']['cycles'],baseline,exported['builds']['baseline']['imem_bytes']))
    for row in validation['winners']:
        table.append(table_row(row['winner'],row['corrected']['cycles'],row['ares'],row['overlay_imem_bytes']))
    frontier = '''# T-23 RSP schedule frontier

Five default-off, bit-exact schedule permutations reduce Ares tile cycles from
823 to 803: **2.430% fewer cycles**, or **2.491% more MACs per emulator cycle**.
No production kernel is changed or promoted. HOST / EMULATOR / SIM evidence,
**UNCLEAN**; no console, SC64, GPU, WRX80 or external-network operation.

All rows are complete 32-row × 64-column, 2,048-MAC tiles: four 218-instruction
iterations. Clocks are the pinned Ares profiler engine's triple units divided
by three. Prelude, dispatch and DMA are excluded. A common taken-branch harness
prevents a prelude/loop pair from escaping per-PC attribution. Data-dependent
outputs are checked on actual initialized tiles; these are not empty timing loops.

'''+ '\n'.join(table)+'''

The corrected model also reports every stall cause in `summary.json`; w1 has
36 vector RAW + 3 branch stalls, 108 dual slots. Ares has a different pairing
stream and therefore different stalls even when totals tie. More dual slots
alone is not the optimization objective.

## Search and verification

'''+f'''Four final reproducible lanes used seeds 2305 (unroll 1/2/4, corrected
objective) and 2306 (unroll 1, joint objective), {stats['attempts']:,} proposals,
{accepted:,} per-lane distinct static-approved schedules, zero static rejections
after constrained generation, and zero one-tile profiled DMEM mismatches.
The static acceptance rate is {100*stats['static_acceptance_rate']:.0f}%; it reflects dependency-preserving generation.
It is not the success rate of arbitrary instruction mutations. The five retained
finalists each pass the unmodified `rsp_equiv` static layer and all **10,059**
tiles on both the interpreter and pinned Ares engine against both C references.
Each also passes the same 10,059 output/guard checks with Ares dual issue enabled;
its timing counters are constant across the corpus. Full-finalist acceptance: 5/5.

'''+replay_note+'''The earliest uncached discovery run is retained separately and excluded from
those four-lane counts; its schedules are reproduced by the cached final run.
Memoization changes only the immutable reference graph, not `static_check`.
No arithmetic instructions are added or removed in the retained winners.
Global bijective register renaming preserves this graph and cannot improve its
bound. The baseline contains no scalar MOVE instruction to remove.

## Lower bound and the 5% criterion

The verifier's `baseline.json` gives SU=34, VU=184 and critical path=177 **unit
instructions** per iteration. Thus max(SU,VU,CP)=184, or **736 per tile**; this
loose issue bound leaves 10.57% versus Ares and cannot by itself justify stopping.

`bound.py` adds mandatory vector RAW latency 4, scalar-load RAW latency 3,
scalar bypass/ACC/flag dependency latency 1, same-unit issue exclusion, the
terminal branch/delay fence, and taken-backedge bubbles. The replayable weighted
path has **198 cycles per iteration**, hence **795 per tile**. A schedule must
respect every edge on that witness, so it cannot beat that floor inside the
verifier's permutation/global-rename domain. This leaves at most **3.402%**
versus 823, below 5%; w1 is only 8 cycles (0.996%) above the floor.

This is a **conditional model proof**, not a proof about all equivalent RSP
programs or physical silicon. Local SSA renaming, arithmetic rewrites and
cross-branch modulo scheduling require a richer proof domain. No universal
under-5% claim is made for those transformations.

The bounded cross-iteration search also explored ×2 and ×4 CFG expansions,
preserving each removed branch's delay instruction and the ABI's fixed t6=4.
Their best screened Ares results were 797 and 799 cycles. The **whole existing
two-command overlay** uses 3,664/4,096 bytes; ×2 requires 4,528 bytes (432 over)
and ×4 requires 6,264 bytes (2,168 over), as confirmed by the actual RSP linker.
They are rejected and are not delivered as bit-exact winners. Their weighted
floors are 783 and 777; ×4 would leave over 5% if the overlay were redesigned.
The isolated-loop harness fitting in IMEM is insufficient. Retaining both
production commands is the default; splitting/removing an overlay is outside
this delivered schedule patch.

## Pairing corrections and provenance

`event_sim/rsp_pipe.py` has the parser/latencies but no named pairing profile.
`codesign/pipeline/rsp.py::simulate_rsp` owns `ares_registers_v1`. The local
`model.py` reuses the former parser/latencies and implements the latter's
in-order group-wait rule with explicit physical vetoes. CTC2/CFC2 cannot pair;
MTC2/LQV vector WAW cannot pair in either order; carry/flag operations earn no
pair; VU+VU cannot pair. The flag veto is deliberately broad. Six focused
tests cover those classes, the bound witness and the real-tile Ares baseline.

SCO-211 evidence: `benchmarks/n64/tick_probe_score_20261029.json`,
`rsp_pairing_probe.family_scores.ares_registers_v1` and `.verification`.
The contradicted families are rejection evidence, not calibration of every
remaining pair. The old 827-cycle hand-ranking used the conservative event_sim
policy. Current named-profile baseline is 823; the explicit physical-veto
baseline is 835. Both current baselines were regenerated, not silently mixed.

The native profile adapter links T-22's existing Ares archive without rebuilding
or modifying shared Ares. Its build receipt pins archive, source, compiler argv,
CPU and output hashes. Host: Apple M2 Ultra/arm64; Apple Clang 21 with
`-O3 -mcpu=native -Wl,-dead_strip`. Functional verification uses the original
T-22 bridge and references. Final whole-overlay RSP ELF text contains each
candidate's exact instruction words once; all five disabled patches reproduce
the baseline text byte for byte. Only `search/` paths are committed.

## T-20 and T-24 handoff

T-20 consumes `winners/w1.json` / `w1.inc`; use **803 Ares cycles per 2,048 MACs**
or **803 corrected Pipe cycles** for the matching inner body. Do not scale whole
command, DMA, dispatch or model latency by this ratio. w1 hoists scale extraction
and pointer preparation into independent VU intervals, preserving ACC/flags,
prefetch addresses, stores, branch and delay slot. The exact word order is the
handoff; T-20 need not repeat the scheduling search.

Apply one `wN.patch` to the pinned kernel and define `T64_RSP_SUPEROPT=N` to opt
in. Each patch is independent; do not stack the five patches. Undefined/zero
retains baseline behavior. `spotcheck.json` drafts top-two A/B/A comparisons for
T-24; it does not authorize or execute a physical run. Physical speed and
byte identity remain unmeasured. Do not translate this gain into a physical
MMAC/s claim or compare this body counter directly with 120.662 MMAC/s.

## Evidence and residuals

Compact final records: `summary.json`, `winners/*.json`, `bound.json` (weighted
path witness), `spotcheck.json`. Reproduction commands are in `README.md`.
Private full candidate orders, per-PC profiles, verifier reports, native
libraries, whole-overlay ELFs, linker failures and manifest live at
`/Volumes/NVM/Tensor64-Private/rsp-superopt/T-23/`.

Residuals: finite functional corpus; uncalibrated pair/ACC/flag timing; a model
bound restricted to its stated graph domain; no full-command or physical gain;
no generalized local-renaming/rewrite proof; rejected unrolls exceed current
whole-overlay IMEM. No training, lockbox scoring or clean-data claim.
'''
    (dest/'frontier.md').write_text(frontier)
    public_bound = {k:v for k,v in bound.items() if k!='bounds'}
    public_bound['full_witness_file'] = str(Path(a.bound).resolve())
    public_bound['witness_row_format'] = 'from to minimum_cycles reason; original resource lists retained in full_witness_file'
    public_bound['bounds'] = {}
    for u,b in bound['bounds'].items():
        public_bound['bounds'][u] = {k:v for k,v in b.items() if k!='witness'}
        public_bound['bounds'][u]['witness'] = [
            f'{e["from"]} {e["to"]} {e["weight"]} {e["reason"]}' for e in b['witness']]
    # Keep the full per-resource graph privately; one compact row per edge is
    # enough to replay the committed weighted path without bloating the repo.
    if Path(a.bound).resolve() == (dest/'bound.json').resolve():
        raise RuntimeError('report destination must differ from full bound evidence')
    (dest/'bound.json').write_text(json.dumps(public_bound,indent=2)+'\n')
    spot = {'schema':'rsp-superopt-physical-spotcheck-draft/v1','status':'DRAFT_NOT_EXECUTED',
            'source_issue':'T-23','physical_owner_issue':'T-24','consumer_issue':'T-20',
            'authorization':'No physical access used or granted by this manifest; T-24 applies its existing console admission and preservation rules.',
            'source_sha256':incumbent().source_sha256,'tile':{'rows':32,'columns':64,'MACs':2048,'seed':1996},
            'conditions':['Same linked overlay except selected schedule; pin ROM/ELF/toolchain and final word readback.',
                          'Exclusive SC64 admission; private raw capture; fixed console/cache/workload/calibration.',
                          'Verify all output and guard bytes before timing; Ares ratio is not physical throughput.'],
            'comparisons':[],'handoff':{'schedule':'winners/w1.json','assembler_patch':'winners/w1.patch',
                                      'pipe_cycles_per_tile':803,'ares_cycles_per_tile':803,
                                      'scope':'2048-MAC Batch inner body only; dispatch/DMA excluded'}}
    for row in validation['winners'][:2]:
        spot['comparisons'].append({'winner':row['winner'],'order':['baseline',row['winner'],'baseline'],
                                    'build_define':f'T64_RSP_SUPEROPT={int(row["winner"][1:])}',
                                    'repeat_tiles':[64,256],'ares_cycles_per_tile':row['ares']['cycles'],
                                    'expected':'All 32 signed32 results and all DMEM guards byte-identical to baseline and C oracle.',
                                    'record':['raw trials','DP_CLOCK/Count with empty control','output bytes','ROM readback','errors'],
                                    'stop_on':['output/guard mismatch','unexplained reset or timing anomaly','readback mismatch']})
    (dest/'spotcheck.json').write_text(json.dumps(spot,indent=2)+'\n')
    for source,name in ((Path(a.profile_dir),'profile-engine'),(Path(a.export).parent,'overlay-builds')):
        target_dir = private/name
        shutil.copytree(source,target_dir,dirs_exist_ok=True)
    manifest = {'schema':'rsp-search-artifacts/v1','groups':{},'note':'Retained source/build failures and full raw evidence. No deletion timer for text.'}
    for group in ('profile-engine','overlay-builds','validation'):
        manifest['groups'][group] = [{ 'path':str(p.relative_to(private)), 'bytes':p.stat().st_size,
                                      'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                                     for p in sorted((private/group).rglob('*')) if p.is_file()]
    (private/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'frontier':str(dest/'frontier.md'),'winners':len(summaries),'static_passes':accepted,'full_corpus_pass':True}))


if __name__ == '__main__':
    main()
