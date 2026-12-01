#!/usr/bin/env python3
"""Pin read-only inputs and consume bounded metadata from the N1/N6 lanes."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
SOURCE=Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
canonical=[
 'SPEC.md',
 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json',
 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_runtime_override_v1.json',
 'experiments/t64_quality/t64cs_hybrid.py',
 'experiments/t64_quality/moe_lookahead.py',
 'experiments/t64_quality/engram_v2.py',
 'codesign/event_sim/multiposition_v1/RESULT.md',
 'codesign/event_sim/multi_position_v1.py',
 'codesign/event_sim/q6_multiposition_event_plan_v1.json',
 'codesign/pipeline/README.md',
 'docs/research_notes/2026-10-22_a2_cdb3moe_physical_results_v1.md',
 'docs/research_notes/2026-10-21_sol11_engram_real_physical_results_v1.md',
 'docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md',
]
workspace=[
 'strict_rdram_candidates.json',
 'sco157_audit/report.md',
 'sco157_audit/arithmetic.json',
 'novel_n1_packed_abi/contract.json',
 'novel_n1_packed_abi/input_manifest.json',
 'novel_n1_packed_abi/primitive_results.json',
 'novel_n1_packed_abi/synthetic/run.json',
 'novel_n1_packed_abi/trained/run.json',
 'novel_n6_asset_map/media_map_v1.json',
 'novel_n6_asset_map/candidate_validation_v1.json',
 'novel_n6_asset_map/page_cache_comparison_v1.json',
]
def save(name,obj):
 (HERE/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
rows=[]
for root,files in [(SOURCE,canonical),(WORK,workspace)]:
 for rel in files:
  p=root/rel
  if not p.exists():
   rows.append(dict(path=str(p),status='ABSENT'))
   continue
  b=p.read_bytes()
  rows.append(dict(path=str(p),status='PRESENT',bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),
                   mtime_utc=datetime.fromtimestamp(p.stat().st_mtime,timezone.utc).isoformat(),
                   role='read-only input; live concurrent source, content digest wins over HEAD'))
arch=json.loads((SOURCE/canonical[1]).read_text())
assert {k:arch[k] for k in ['d_model','n_groups','n_physical_layers','loops','head_rank','vocab_size']} == {
 'd_model':512,'n_groups':5,'n_physical_layers':2,'loops':2,'head_rank':128,'vocab_size':16384}
assert arch['engram_v2'] and not arch['use_engram']
save('candidate_geometry.json',dict(label='HOST source geometry / UNCLEAN',architecture=arch,
     source_behavior='engram_v2 activates v2 independently; legacy use_engram must be false',
     runtime_context_scenarios=[128,256],training_max_seq_len=arch['max_seq_len'],
     assumptions=['272-byte input rows are a scenario, not verified exporter layout',
                  'INT4 weights: codes plus 2-byte scale/512 params, awaiting N1/export binding',
                  'KV row: 256 INT8 bytes plus 16 fixture scale bytes, deployment ABI unresolved',
                  'single expert staging, two resident core layers/group, head streamed in 256-row blocks']))
n1=json.loads((WORK/'novel_n1_packed_abi/primitive_results.json').read_text())
n6=json.loads((WORK/'novel_n6_asset_map/candidate_validation_v1.json').read_text())
numerical={}
for lane in ['synthetic','trained']:
 p=WORK/'novel_n1_packed_abi'/lane/'run.json'
 if p.exists():
  data=json.loads(p.read_text())
  numerical[lane]=dict(summary=data.get('summary'),source_hashes_unchanged=data.get('source_hashes_unchanged'),
                        interpretation='HOST diagnostic differences; no quality or packed-runtime promotion claim')
save('consumed_lanes.json',dict(label='HOST / UNCLEAN; snapshot, not lane acceptance',
     n1=dict(contract=json.loads((WORK/'novel_n1_packed_abi/contract.json').read_text()),
             primitive_exact_passes=n1['exact_passes'],primitive_cases=n1['cases_count'],
             diagnostic_failures=[{k:c[k] for k in ['case','reason','correct_adapter','expected_error','returned_token'] if k in c}
                                  for c in n1['cases'] if not c['exact_pass']],
             graph_run_summaries=numerical,
             implication='candidate numerical ABI is not ready; canary trace must remain a fixture'),
     n6=dict(candidate_status=n6['candidate_status'],status=n6['status'],errors=n6['errors'],
             paging_policy_qualification=n6['page_cache_comparison']['policy_qualification'],
             implication='no resolved tensor/section map; no usable direct PI address or paging service credit'),
     privacy='No prompt text, checkpoint tensors, corpus or lockbox accessed by N2'))
save('source_manifest.json',dict(schema='tensor64.n2.source-manifest.v1',
     created_at=datetime.now(timezone.utc).isoformat(),
     canonical_head=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip(),
     workspace_head_at_snapshot=subprocess.check_output(['git','-C',str(WORK),'rev-parse','HEAD'],text=True).strip(),
     sources=rows,
     corpus_reads=[dict(path=str(SOURCE/'n64-reference'/name),access='Desktop Commander read_file on Mac Pro',
                        revision='local curated corpus; primary source navigation only',
                        byte_digest=None,reason='native read response is text, not an exact-byte digest',
                        rights='local evidence only; not redistributed')
                   for name in ['INDEX.md','TENSOR64_RELEVANT_FINDINGS.md','UNANSWERED_QUESTIONS.md']],
     timing_policy='Historical PHYS notes retain their own domains; no candidate duration imported',
     writes_scope=str(HERE)))
print(json.dumps({'pinned_sources':len(rows),'N1_primitive_passes':n1['exact_passes'],
                  'N1_primitive_cases':n1['cases_count'],'N6':n6['candidate_status']}))
