"""Aggregate the two frozen paired receipts; CPU only, selection only."""
import hashlib,json,math,sys
from pathlib import Path
expected={'1996':'225a9c4e622280ec2f0b3487c02f93f0bd1f52a8ea60af23c58777414aff4474','1997':'424584018c825eef4c968d8b0306dbafe3936529f16c12db26115ad285d3f1a7'}
root=Path(sys.argv[1]);out=Path(sys.argv[2]);deltas={}
for seed,h in expected.items():
 p=root/(seed+'_PAIRED_BPB.json');raw=p.read_bytes()
 if hashlib.sha256(raw).hexdigest()!=h:raise ValueError('paired receipt hash')
 d=json.loads(raw)
 if d['documents']!=499 or d['bytes']!=2588362 or d['panel_manifest_sha256']!='fd57fbbaea35d61a927b71a006fa70e1cf302e16fab23455d1f461f6f24d0881' or d['paired_document_bootstrap']['seed']!=20261101 or d['paired_document_bootstrap']['resamples']!=10000:raise ValueError('panel or bootstrap mismatch')
 x=d['KD_minus_CE_bits_per_byte']
 if not math.isfinite(x):raise ValueError('nonfinite delta')
 deltas[seed]=x
mean=math.fsum(deltas.values())/2
result={'label':'UNCLEAN','source_sha256':expected,'seed_delta_bpb':deltas,'mean_kd_minus_ce_bpb':mean,'threshold_max_bpb':-0.005,'gate_pass':mean<=-0.005,'scope':'Stage A selection; descriptive two-seed pilot; no causal or text quality claim','limits':['178/4 legacy hits unresolved; 297/2 lexical exclusions not independently dispositioned','semantic, near-duplicate, source-family and all-turn audits incomplete','CE dense head vs KD chunked head']}
with out.open('x',encoding='utf8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(result,indent=2))
