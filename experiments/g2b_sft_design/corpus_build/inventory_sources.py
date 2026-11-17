#!/usr/bin/env python3
"""Read-only acquisition inventory for the D640 standard-corpus build."""
from __future__ import annotations
import glob, json, os
from pathlib import Path
import pyarrow.parquet as pq

ACQ = Path('/Volumes/Vault/Tensor64/acquisition_20261115')
CC = Path('/Volumes/NVM/Tensor64-Private/working/sco292_demo_dryrun_v1/clean-source-v1/experiments/t64_quality/g4a_fetch_list_cc_v1.json')

def main() -> None:
    report = {'acquisition_root': str(ACQ), 'sources': []}
    for name in ('fineweb_edu_dedup', 'dclm_edu', 'cosmopedia_v2'):
        paths = sorted(glob.glob(str(ACQ / name / '**/*.parquet'), recursive=True))
        rows = size = 0
        errors = []
        fields = set()
        for raw in paths:
            path = Path(raw)
            try:
                parquet = pq.ParquetFile(path)
                rows += parquet.metadata.num_rows
                size += path.stat().st_size
                fields.update(parquet.schema_arrow.names)
            except Exception as exc:
                errors.append({'path': str(path), 'error': str(exc)})
        report['sources'].append({'name': name, 'files_present': len(paths),
                                  'rows_in_present_files': rows, 'bytes_present': size,
                                  'fields_union': sorted(fields), 'errors': errors})
    manifest = json.loads(CC.read_text())
    cc_files = [item for item in manifest['files'] if item.get('name') == 'common_corpus']
    report['common_corpus'] = {'manifest': str(CC), 'revision': '307910e4c5d040d6f318e6edf2a2b97849155771',
                               'shards_pinned': len(cc_files),
                               'bytes_pinned': sum(int(item.get('size', 0)) for item in cc_files),
                               'local_shards': 0,
                               'note': 'remote pinned shards are not counted as locally tokenized'}
    print(json.dumps(report, indent=2, sort_keys=True))

if __name__ == '__main__':
    main()
