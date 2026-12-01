#!/usr/bin/env python3
"""Verify final result identities and package only the owned public/synthetic output."""
import datetime
import hashlib
import json
from collections import Counter
from pathlib import Path
import zipfile

from shadow_decoder import expand_microtrace

H=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=json.loads((H/'results/summary.json').read_text())
manifest=json.loads((H/'results/graph_manifest.json').read_text())
ledger=json.loads((H/'unpriced_ledger.json').read_text())
assert len(s['cases'])==48 and len(s['adversarial_tests'])==13
assert all(c['replay']['status']=='PASS' for c in s['cases'])
assert all(t['status']=='PASS' for t in s['adversarial_tests'])
assert len(manifest)==16 and ledger['coverage']['all_event_kinds_covered']
assert ledger['coverage']['expanded_micro_nodes_checked']>0
assert all(c['wall_model']['wall_ticks'] is None and c['actual_committed_text_outputs'] is None for c in s['cases'])
assert all(sha(H/'results'/e['path'])==e['sha256'] for e in manifest)

def verify_graph_expansion(graph):
    """Re-expand exported bodies and check byte conservation and DMEM bounds."""
    checked_nodes=pi_segments=matrix_events=0
    for event in graph['events']:
        template=event.get('microtrace')
        if not template:
            continue
        totals=Counter()
        macs=0
        expected_offset=event.get('attrs',{}).get('offset')
        for node in expand_microtrace(event):
            checked_nodes+=1
            totals.update(node['bytes'])
            macs+=node['macs']
            if template['type']=='pi_segments':
                n=node['bytes']['pi_cart_to_rdram']
                prefix='symbolic_asset+'
                source=node['addresses']['source']
                assert source.startswith(prefix)
                offset=int(source[len(prefix):])
                assert offset==expected_offset
                assert 0<n<=template['max_segment_bytes']
                assert offset%65536+n<=65536
                expected_offset+=n
                pi_segments+=1
            elif template['type']=='q6_fixture_tiled_matrix':
                address=node['addresses'].get('DMEM')
                if address is not None:
                    assert any(address==span for span in template['dmem_regions'].values())
                    start,size=address
                    assert 0<=start and start+size<=4096
            else:
                raise AssertionError('unknown nested body '+repr(template.get('type')))
        if template['type']=='pi_segments':
            assert totals==Counter({'pi_cart_to_rdram':event['bytes']['pi_cart_to_rdram']})
            assert event['bytes']['pi_cart_to_rdram']==event['bytes']['rdram_write']
            assert event['bytes']['pi_cart_to_rdram']==template['length']
            assert expected_offset==event['attrs']['offset']+template['length']
        else:
            matrix_events+=1
            expected={key:value for key,value in event['bytes'].items() if key.startswith('sp_')}
            assert dict(totals)==expected
            assert event['bytes']['rdram_read']==event['bytes']['sp_rdram_to_dmem']
            assert event['bytes']['rdram_write']==event['bytes']['sp_dmem_to_rdram']
            assert macs==event['bytes']['macs']
            regions=list(template['dmem_regions'].values())
            assert all(0<=start and start+size<=4096 for start,size in regions)
            assert all(not (a<b+nb and b<a+na)
                       for i,(a,na) in enumerate(regions)
                       for b,nb in regions[i+1:])
            assert template['dmem_peak_bytes']==max(start+size for start,size in regions)
            assert template['dmem_peak_bytes']<=4096
    return checked_nodes,pi_segments,matrix_events

expanded_nodes=expanded_pi_segments=expanded_matrix_events=expanded_graphs=0
with zipfile.ZipFile(H/'graphs.zip') as z:
 graph_names=sorted(n for n in z.namelist() if n.startswith('graphs/') and n.endswith('.json'))
 assert len(graph_names)==16
 for e in manifest:
  raw=z.read('graphs/'+e['path'])
  assert hashlib.sha256(raw).hexdigest()==e['sha256']
  assert len(raw)==e['bytes']
  graph=json.loads(raw)
  nodes,segments,matrices=verify_graph_expansion(graph)
  expanded_nodes+=nodes
  expanded_pi_segments+=segments
  expanded_matrix_events+=matrices
  expanded_graphs+=1
 assert set(graph_names)=={'graphs/'+e['path'] for e in manifest}
assert expanded_graphs==16
assert expanded_nodes==ledger['coverage']['expanded_micro_nodes_checked']
assert expanded_matrix_events>0 and expanded_pi_segments>0
record=dict(label='HOST / ANALYTIC / UNCLEAN',
 completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 command='PYTHONDONTWRITEBYTECODE=1 python3 novel_n2_shadow_decoder/shadow_decoder.py',
 exit_code=0,cases_passed=48,adversarial_tests_passed=13,
 source_sha256=sha(H/'shadow_decoder.py'),log_sha256=sha(H/'replay.log'),
 package_command='PYTHONDONTWRITEBYTECODE=1 python3 novel_n2_shadow_decoder/verify_and_package.py',
 graph_manifest_verified=16,unpriced_event_kinds=ledger['coverage']['event_kinds'],
 expanded_micro_nodes_checked=ledger['coverage']['expanded_micro_nodes_checked'],
 package_expansion=dict(exported_graphs=expanded_graphs,nested_nodes=expanded_nodes,
                        pi_segments=expanded_pi_segments,matrix_bodies=expanded_matrix_events,
                        byte_totals='PASS',pi_64KiB_boundaries='PASS',dmem_regions='PASS'),
 null_candidate_time_and_actual_output_denominators=True,physical_operations=0,
 tests_do_not_show='trained arithmetic, real state parity, strict candidate fit, real text or N64 timing',
 attempts={'attempt01':'48 passed before reservation/microtrace additions',
           'attempt02':'48 passed before immutable embedding identity/query RoPE/head-rank additions',
           'attempt03':'interrupted with exit 143 to finish operator coverage',
           'final':'replay.log; only this source hash binds final results'})
(H/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
(H/'package.log').write_text(json.dumps(record)+'\n')
files=[
 'README.md','shadow_decoder.py','pin_sources.py','make_ledger.py','write_report.py','verify_and_package.py',
 'candidate_geometry.json','consumed_lanes.json','source_manifest.json','lane_document_receipts.json',
 'implementation_packet.md','report.md','unpriced_ledger.json','verification.json','graphs.zip',
 'pin.log','replay.log','ledger.log','report_generation.log','package.log',
 'attempt01_replay.log','attempt02_replay.log','attempt03_replay.log','smoke.log',
 'results/summary.json','results/graph_manifest.json','results/report_table.json','results/microtrace_example.json']
entries=[dict(path=f,bytes=(H/f).stat().st_size,sha256=sha(H/f)) for f in files]
(H/'deliverable_files.json').write_text(json.dumps(entries,indent=2)+'\n')
with zipfile.ZipFile(H/'deliverable.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for f in files+['deliverable_files.json']:
  z.write(H/f,H.name+'/'+f)
result=record|{'bundle_bytes':(H/'deliverable.zip').stat().st_size,
               'bundle_sha256':sha(H/'deliverable.zip')}
print(json.dumps(result))
