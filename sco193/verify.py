"""Cross-check accounting identities against retained evidence; no ML imports."""
from pathlib import Path
import csv
import hashlib
import json
import math

r=Path(__file__).resolve().parent
x=json.loads((r/'accounting.json').read_text())
checks=[]
def check(name,value):
    assert value,name
    checks.append(name)
check('scenario coverage',len(x['rows'])==432 and len(x['memory'])==24)
check('AR control sensitivities',len(x['ar_controls_assumed'])==72)
check('GQA loop-shared matrix work',x['matrix_macs_total']==55822336)
check('QK/AV explicit omission',x['attention_qk_av_macs_per_position_ctx256']==5242880)
check('INT4 expert packing independent identity',983040//2+2*(983040//512)==495360)
check('retained exporter membership sum',4227072+427824992+264192+58287360+1089792==491693408)
check('parameter inclusion',932064256+74240==932138496)
check('table split',932138496-805317632==126820864)
check('row ABI cartridge payload',8751360+49536000+4456448+1089792+264192+148480==64246272)
check('sector-safe table bytes',sum(4*math.ceil(n/15)*512 for n in [1179649,1966123])==429504512)
check('surrogate parameter estimate',10*(2*256*256+2*256*64+3*256*352+10*3*256*320)+16384*256+128*(16384+256)+2*256*256+8*8191*32+37120==37507072)
q=json.loads((r/'evidence/q6_host_aggregation.json').read_text())
check('Q6 raw median input binding',all(x['q6_count_medians_PHYS_diagnostic'][str(m)]==q['median_raw_Count_ticks'][str(m)]['A'] for m in [1,2,4,8]))
check('Q6 diagnostic no timing promotion',json.loads((r/'evidence/q6_lineage_audit.json').read_text())['verdict']=='INELIGIBLE_EXPERIMENT_MISMATCH')
check('CSV denominator coverage',len(list(csv.DictReader((r/'break_even.csv').open())))==432)
for row in x['rows']:
    check_value=row['passes']==row['s']+row['clean_passes'] and math.isclose(row['g_max']*row['passes'],row['b'])
    assert check_value
    assert math.isclose(row['commits_min_if_best_AR_2x'],2*row['commits_min_plain_AR'])
    assert row['pi_only_g_min']>=1
check('all pass and acceptance denominators',True)
check('exact fixed reservation',sum(x['memory'][0]['fixed_named'].values())==3363664)
check('DMEM reserved maximum',all(m['dmem_allocated']==4096 and m['dmem_active_payload_plus_queue']<=4096 for m in x['memory']))
check('no invented complete peak',all(m['complete_peak_bytes'] is None for m in x['memory']))
manifest=json.loads((r/'source_manifest.json').read_text())
for src in manifest['files']:
    assert hashlib.sha256(Path(src['path']).read_bytes()).hexdigest()==src['sha256'],src['path']
check('source bytes unchanged since packaging',True)
text=(r/'report.md').read_text()
check('all tables rendered',all('<!-- END_'+k+' -->' in text for k in ['TRAFFIC_TABLE','MEMORY_TABLE','BREAK_EVEN_TABLE']))
check('required caveats','No independent review exists' in text and 'not identifiable' in text and 'UNCLEAN' in text)
check('full manual loading receipt',len(json.loads((r/'skills_loaded.json').read_text())['loaded'])==21)
(r/'verification.json').write_text(json.dumps({'label':'HOST stdlib arithmetic/artifact checks / UNCLEAN','checks_passed':len(checks),'checks':checks,'model_imports':False,'independent_review':False},indent=2)+'\n')
print(json.dumps({'checks_passed':len(checks),'status':'PASS'},indent=2))
