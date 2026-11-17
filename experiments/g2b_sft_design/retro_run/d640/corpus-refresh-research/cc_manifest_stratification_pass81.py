#!/usr/bin/env python3
"""Summarize the existing successful 320-shard G4a metadata scan by folder/license."""
import collections,json
from pathlib import Path
R=Path(__file__).resolve().parent
src=json.loads((R/'cc_g4a_manifest_written_license_pass57.json').read_text())
assert src['manifest_files']==320 and src['files_success']==320 and src['files_failed']==0
licenses=collections.Counter(); rows=collections.Counter(); folders=collections.defaultdict(collections.Counter); subtypes=collections.defaultdict(collections.Counter); selected=collections.Counter()
for f in src['per_file']:
 folder=f['path'].split('/')[0]; subtype=f['path'].split('/')[-1]
 for lic,n in f['english_written_license_tokens'].items():
  licenses[lic]+=n;folders[folder][lic]+=n;subtypes[subtype][lic]+=n
 for lic,n in f['english_written_license_rows'].items(): rows[lic]+=n
for d in (folders,subtypes):
 for k,v in d.items():selected[k]=v['Public Domain']+v['CC0']
out={'source':'cc_g4a_manifest_written_license_pass57.json','files':len(src['per_file']),'folders':len(folders),'raw_scan_errors':src['files_failed'],'english_written_license_tokens':dict(licenses.most_common()),'exact_PD_CC0_pleias_tokens':licenses['Public Domain']+licenses['CC0'],'exact_PD_CC0_rows':rows['Public Domain']+rows['CC0'],'folder_exact_PD_CC0_pleias_tokens':dict(sorted((k,v['Public Domain']+v['CC0']) for k,v in folders.items())),'folder8_share_of_total_PD_CC0':(folders['common_corpus_8']['Public Domain']+folders['common_corpus_8']['CC0'])/(licenses['Public Domain']+licenses['CC0']),'top_10_subtypes_PD_CC0_pleias_tokens':dict(sorted(((k,v['Public Domain']+v['CC0']) for k,v in subtypes.items()),key=lambda x:-x[1])[:10]),'interpretation':'All 320 shards were successfully metadata-scanned in pass57. Exact English+Written+PD/CC0 sum is 23,176,476,202 PleIAs-token counts, not D640 tokens and not globally unique. Folder 8 has a materially lower selected amount than other folders; the pass80 zero-eligible first shard is consistent with this folder-level heterogeneity. Folder-level counts remain before exact cross-file dedup, near-duplicate filtering, quality and heldout filtering.'}
(R/'cc_manifest_stratification_pass81.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
