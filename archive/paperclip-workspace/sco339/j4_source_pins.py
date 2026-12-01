"""Verify historical source pins and inventory Python source; no model execution."""
import hashlib,json,sys
from pathlib import Path

base=Path(r'E:\Tensor64\sco165\source_v2')
work=Path(r'E:\Tensor64\sco339_eval_20261101')
pins=json.loads((work/'j4_expected_source_pins_v1.json').read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
results={rel:{'expected':expected,'actual':sha(base/rel)} for rel,expected in pins.items()}
bad=[rel for rel,r in results.items() if r['expected']!=r['actual']]
inventory={str(p.relative_to(base)).replace('\\','/'):sha(p) for p in sorted(base.rglob('*.py')) if p.is_file()}
out=work/'UNCLEAN_J4_SOURCE_PINS_V1.json'
receipt={'label':'UNCLEAN','residuals':['178 train and 4 validation legacy hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT audits incomplete'],'pinned_files':results,'mismatches':bad,'python_inventory':inventory,'limits':'Static file inventory, not proof of all dynamic imports, external packages, or launch-time immutability.'}
with out.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2,sort_keys=True)
print(json.dumps({'path':str(out),'sha256':sha(out),'pins_checked':len(results),'mismatches':bad,'python_files':len(inventory)}))
if bad:sys.exit(1)
