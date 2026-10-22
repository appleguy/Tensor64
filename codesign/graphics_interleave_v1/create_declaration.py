#!/usr/bin/env python3
"""Create the measurement manifest and PRE-calibration held-out split exactly once."""
import hashlib,json,pathlib
P=pathlib.Path('/Volumes/NVM/AI Agent Runtime/tmp/t64-codesign/chatgpt-232a')
D=[]
SRC='docs/research_notes/2026-10-20_rdram_physical_answers_v1.md'
def add(id,metric,value,vi='active640',dev=1,bank=0,source='B-P2 v2',**kw):
    D.append(dict(id=id,metric=metric,observed=value,vi=vi,device=dev,bank=bank,source=source,source_file=SRC,**kw))
for name,v,dev,bank in [('d0b0',371.6,0,0),('d0b1',350.7,0,1),('d1',350.9,1,0)]:
    add('v2_lw_on_'+name,'lw_ns',v,dev=dev,bank=bank)
for name,v,dev,bank in [('d0b0',344.0,0,0),('d0b1',344.2,0,1),('d1',344.2,1,0)]:
    add('v2_lw_off_'+name,'lw_ns',v,'off',dev,bank)
for metric,active,off in [('row_hit_ns',372.3,344.0),('row_miss_ns',433.2,424.2)]:
    add('v2_'+metric+'_on_d0',metric,active,dev=0,bank=0)
    add('v2_'+metric+'_off_d0',metric,off,'off',0,0)
for name,on,off,dev in [('d0',441.5,413.5,0),('d1',427.3,413.5,1)]:
    add('v2_fill_on_'+name,'fill64_ns',on,dev=dev)
    add('v2_fill_off_'+name,'fill64_ns',off,'off',dev)
for name,on,off,dev in [('d0',172.2,157.9,0),('d1',165.9,157.8,1)]:
    add('v2_sp_on_'+name,'sp1k_ticks',on,dev=dev)
    add('v2_sp_off_'+name,'sp1k_ticks',off,'off',dev)
for metric,vals in [
 ('ld_ns',[384.7,369.8,370.1,369.7]),
 ('sw_ns',[123.1,123.1,123.3,111.5]),
 ('fill64_ns',[441.6,426.9,427.0,426.9]),
 ('fill_stride2k_ns',[513.9,502.0,501.7,501.1]),
 ('sp4k_ticks',[568.4,546.5,547.8,547.2]),
 ('sp1k_ticks',[172.6,158.1,166.8,167.6]),
]:
    for dev,v in enumerate(vals):
        add('s1_'+metric+'_d'+str(dev),metric,v,dev=dev,source='B-P2 s1')
add('s1_sp_pi_same','sp_pi_ratio',1.059,source='B-P2 s1',pi_placement='same_bank',reported_range=[1.058,1.060])
add('s1_sp_pi_other','sp_pi_ratio',1.040,source='B-P2 s1',pi_placement='other_device',reported_range=[1.038,1.042])
add('s1_pi_256k','pi256k_ticks',831954.0,source='B-P2 s1',reported_range=[831894,832014])
holdout={
 'v2_lw_on_d0b0','v2_lw_off_d1','v2_lw_on_d1',
 'v2_row_hit_ns_on_d0','v2_row_miss_ns_off_d0',
 'v2_fill_on_d0','v2_fill_off_d0','v2_sp_on_d0','v2_sp_off_d1',
 's1_ld_ns_d2','s1_ld_ns_d3','s1_sw_ns_d3',
 's1_fill64_ns_d2','s1_fill64_ns_d3',
 's1_fill_stride2k_ns_d2','s1_sp4k_ticks_d2','s1_sp4k_ticks_d3',
 's1_sp1k_ticks_d3'
}
assert all(x in {d['id'] for d in D} for x in holdout)
assert len(holdout)*10>=len(D)*3
for d in D: d['partition']='heldout' if d['id'] in holdout else 'train'
obj={'schema':'t64-rdram-calibration-v1','frozen_before_calibrate':True,
 'evidence_class':'MEASURED-PHYS inputs, source-reported medians or midpoints of explicitly labeled source ranges',
 'scope':'Curated 2026-10-20 B-P2 s1/v2 published numerical calibration cases ONLY, not all 152 physical probe assertions. Held-out >=30% of THIS declared numerical fit corpus.',
 'do_not_fit_on':'heldout',
 'source_limits':[
  'B-P2 s1 header failed strict verification (lost START); retained timing case CRC passed lenient reconstruction.',
  'B-P2 v2 strictly verified; values are published aggregates, not raw per-trial distributions.',
  'sp_pi_ratio and pi256k_ticks are published range midpoints with reported_range attached; not individual measured medians.',
  's1 SP 1KiB windows may vary with VI phase; no per-case uncertainty samples available.'
 ],
 'counts':{'all':len(D),'heldout':len(holdout),'train':len(D)-len(holdout),'holdout_fraction':len(holdout)/len(D)},
 'cases':D}
out=P/'heldout_declaration_v1.json'
assert not out.exists(), 'declaration already exists; NEVER overwrite'
out.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
sha=hashlib.sha256(out.read_bytes()).hexdigest()
with (P/'SHA256SUMS').open('x') as f:f.write(f'{sha}  {out.name}\n')
print('FROZEN',len(D),'total,',len(holdout),'held-out;',sha)
