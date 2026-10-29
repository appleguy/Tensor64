"""Render derived tables and record exact source/skill lineage, stdlib only."""
from pathlib import Path
import hashlib
import json
import re
import subprocess

root=Path(__file__).resolve().parent
repo=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
corpus=Path('/Volumes/NVM/n64-research')
data=json.loads((root/'accounting.json').read_text())

def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])

traffic=[]
for b in [2,4,8]:
 for s in [1,2,4,8]:
  r=next(r for r in data['rows'] if (r['b'],r['s'],r['clean_passes'],r['union_mode'],r['expert_loop_reads'],r['rung'])==(b,s,0,'uniform',2,'stock'))
  traffic.append([b,s]+[f"{r[k]:,.3f}" if k=='expert_B' else f"{r[k]:,}" for k in ['trunk_B','expert_B','head_B','input_B','engram_useful_sd_B','engram_sector_sd_B','engram_bridge_pi_B']])
tables={'TRAFFIC_TABLE':table(['b','s','Trunk B/block','Experts B/block','Head B/block','Input B/block','Useful SD B','SD sector B','SD bridge PI B'],traffic)}
mem=[]
for b in [2,4,8]:
 for s in [1,2,4,8]:
  m=next(m for m in data['memory'] if (m['b'],m['s'],m['j'])==(b,s,1))
  mem.append([b,s,f"{sum(m['activations'].values()):,}",f"{sum(m['extra'].values()):,}",f"{m['clean_block_kv_shadow']:,}",f"{m['named_sum']:,}",f"{m['strict_room_before_runtime']:,}",4096])
tables['MEMORY_TABLE']=table(['b','s','Activation B','Extra mask/step/route B','Clean KV shadow B','Named total B','Strict room before omissions B','DMEM allocated B'],mem)
be=[]
for b in [2,4,8]:
 for s in [1,2,4,8]:
  rr=[r for r in data['rows'] if (r['b'],r['s'],r['clean_passes'],r['union_mode'],r['expert_loop_reads'])==(b,s,1,'uniform',2)]
  be.append([b,s,f"{b/s:.3f}",f"{b/(s+1):.3f}"]+[f"{r['g_min_plain_AR']:.3f}η" for r in rr]+[f"{r['commits_min_plain_AR']:.3f}η" for r in rr])
tables['BREAK_EVEN_TABLE']=table(['b','s','Max g j0','Max g j1','g_min stock','g_min geometry','g_min fast','U_min stock j1','U_min geometry j1','U_min fast j1'],be)
report=(root/'report.md').read_text()
for key,value in tables.items():
    start=f'<!-- {key} -->'; end=f'<!-- END_{key} -->'
    if end in report:
        report=re.sub(re.escape(start)+'.*?'+re.escape(end),lambda _:start+'\n\n'+value+'\n\n'+end,report,flags=re.S)
    else:
        report=report.replace(start,start+'\n\n'+value+'\n\n'+end)
(root/'report.md').write_text(report)

paths=[
 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json',
 'experiments/t64_quality/t64cs_hybrid.py','experiments/t64_quality/moe_lookahead.py',
 'experiments/t64_quality/engram_v2.py','experiments/t64_quality/export_tile_bits_v1.py',
 'experiments/t64_quality/qat_bits_v1.py','codesign/event_sim/multi_position_v1.py',
 'benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6.S',
 'benchmarks/n64/rsp_multipos_i4_probe/main_q6.c',
 'benchmarks/n64/rsp_multipos_i4_probe/q6_candidate_contract.json',
 'benchmarks/n64/rsp_multipos_i4_probe/RESULT.md',
 'docs/research_notes/2026-10-29_tick_m_q6_score_v1.json',
 'docs/research_notes/2026-10-29_rdram_stock_baseline_v1.md',
 'docs/research_notes/2026-10-29_rdram_geometry_expansion_v1.md',
 'docs/research_notes/2026-10-24_fast_pi_headroom_v1.md',
 'docs/research_notes/2026-10-24_fast_pi_soak_v1.md',
 'docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md',
 'docs/research_notes/2026-10-27_spec_decode_acceptance_replay_host_v1.md',
 'benchmarks/n64/e2e_decoder_v1/e2e_core.h',
]
absolute=[repo/p for p in paths]+[
 root.parent/'sco133/retained_exporter_manifest.json',
 root.parent/'novel_n5_joint_acceptance/README.md',
 root.parent/'novel_n5_joint_acceptance/results_source_geometry/tables.md',
 root.parent/'novel_n5_joint_acceptance/results_source_geometry/summary.json',
 root.parent/'sco157_audit/q6-new-capture-summary.json',
 corpus/'n64-reference/flashcarts/sc64/source/docs/01_memory_map.md',
 corpus/'n64-reference/manuals/sgi/RSP_PROGRAMMERS_GUIDE_SOURCE_NOTES.md',
 corpus/'skills/n64-summercart64/references/cart_sdram_map.md',
]
records=[]
for p in absolute:
    b=p.read_bytes()
    records.append({'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),
                    'line_count':len(b.splitlines())})
# Preserve aggregate/receipt evidence only; never copy private raw captures.
for source,name in [(repo/'docs/research_notes/2026-10-29_tick_m_q6_score_v1.json','q6_lineage_audit.json'),
                    (root.parent/'sco157_audit/q6-new-capture-summary.json','q6_host_aggregation.json')]:
    (root/'evidence'/name).write_bytes(source.read_bytes())
revisions={str(p):subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip() for p in [repo,corpus,root.parent]}
out={'label':'HOST source hashing / UNCLEAN; working bytes may be dirty; HEAD is not byte identity',
     'git_heads_at_packaging':revisions,'files':records,
     'locators':{
      't64cs_hybrid.py':'attention: source lines 351-373; model init 391-420; loop/KV/routing/injection 570-657; head 660-689',
      'moe_lookahead.py':'routing meanings lines 1-24; shifted early state 74-81; byte-only footprint 139-146',
      'rsp_multipos_q6.S':'DMEM layout lines 5-32; relocated activation load in dot_and_accumulate; group DMA/commands',
      'SC64 map':'upstream a1e7996d2cbece686820a5c785029c68514f17b0 docs/01_memory_map.md:39-65',
      'SGI RSP guide':'Version 1.1 cover / revision 1.0 internal; printed pp23-31,96-97; private original SHA in source note',
     }}
(root/'source_manifest.json').write_text(json.dumps(out,indent=2)+'\n')

manual=(corpus/'skills/MANUAL_LOADING.md').read_text()
names=['n64-corpus-navigation','n64-platform-overview','n64-reference-research','n64-reference','n64-corpus-retrieval',
       'tensor64-codesign','t64-ml-research','t64-training-knowledge','tensor64-evidence',
       'n64-rdram-floorplan-codesign','n64-pi-dma-analysis','n64-rdram-and-ri','n64-cache-and-dma-coherency',
       'n64-vr4300-cache-management','n64-rsp-and-sp-dma','n64-cartridge-streaming-engram',
       'n64-summercart64','n64-physical-measurement','z-agent-tensor64-hil']
skills=[]
for name in names:
    line=next(l for l in manual.splitlines() if l.startswith('| `'+name+'` |'))
    path=Path(re.findall(r'`([^`]+)`',line)[1]); b=path.read_bytes()
    skills.append({'name':name,'path':str(path),'sha256':hashlib.sha256(b).hexdigest(),'read':'full SKILL.md manually in this run'})
for name in ['codesign-provenance','physical-evidence']:
    p=repo/'.agents/skills'/name/'SKILL.md'
    skills.append({'name':name,'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'read':'full SKILL.md manually in this run'})
(root/'skills_loaded.json').write_text(json.dumps({'manual':str(corpus/'skills/MANUAL_LOADING.md'),
 'loaded':skills,'missing_paths':[],'intentional_skips':'Console execution/build-loop, firmware/boot, graphics/audio, electrical hardware design, unrelated peripherals and Falcon exact decode.'},indent=2)+'\n')
print(json.dumps({'tables':'rendered','source_records':len(records),'skills_loaded':len(skills)},indent=2))
