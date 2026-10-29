#!/usr/bin/env python3
"""Verify final result identities and package only the owned public/synthetic output."""
import datetime
import hashlib
import json
from pathlib import Path
import zipfile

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
with zipfile.ZipFile(H/'graphs.zip') as z:
 assert len([n for n in z.namelist() if n.startswith('graphs/')])==16
 for e in manifest:
  assert hashlib.sha256(z.read('graphs/'+e['path'])).hexdigest()==e['sha256']
record=dict(label='HOST / ANALYTIC / UNCLEAN',
 completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 command='PYTHONDONTWRITEBYTECODE=1 python3 novel_n2_shadow_decoder/shadow_decoder.py',
 exit_code=0,cases_passed=48,adversarial_tests_passed=13,
 source_sha256=sha(H/'shadow_decoder.py'),log_sha256=sha(H/'replay.log'),
 graph_manifest_verified=16,unpriced_event_kinds=ledger['coverage']['event_kinds'],
 expanded_micro_nodes_checked=ledger['coverage']['expanded_micro_nodes_checked'],
 null_candidate_time_and_actual_output_denominators=True,physical_operations=0,
 tests_do_not_show='trained arithmetic, real state parity, strict candidate fit, real text or N64 timing',
 attempts={'attempt01':'48 passed before reservation/microtrace additions',
           'attempt02':'48 passed before immutable embedding identity/query RoPE/head-rank additions',
           'attempt03':'interrupted with exit 143 to finish operator coverage',
           'final':'replay.log; only this source hash binds final results'})
(H/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
files=[
 'README.md','shadow_decoder.py','pin_sources.py','make_ledger.py','write_report.py','verify_and_package.py',
 'candidate_geometry.json','consumed_lanes.json','source_manifest.json','lane_document_receipts.json',
 'implementation_packet.md','report.md','unpriced_ledger.json','verification.json','graphs.zip',
 'pin.log','replay.log','ledger.log','report_generation.log',
 'attempt01_replay.log','attempt02_replay.log','attempt03_replay.log','smoke.log',
 'results/summary.json','results/graph_manifest.json','results/report_table.json','results/microtrace_example.json']
entries=[dict(path=f,bytes=(H/f).stat().st_size,sha256=sha(H/f)) for f in files]
(H/'deliverable_files.json').write_text(json.dumps(entries,indent=2)+'\n')
with zipfile.ZipFile(H/'deliverable.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for f in files+['deliverable_files.json']:
  z.write(H/f,H.name+'/'+f)
print(json.dumps(record|{'bundle_bytes':(H/'deliverable.zip').stat().st_size,
                         'bundle_sha256':sha(H/'deliverable.zip')}))
