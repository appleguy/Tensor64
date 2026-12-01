import json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'prereg_live.json').read_text())
extra='''

## CPU-only prelaunch evidence, 2026-11-02

All 6,096 planned replay-input microbatches match their recorded truncated SHA-256 values. An independent pass intersected each cached row's mass-floor eligibility with its replay target mask across all 381 updates: 44,429,428 eligible rows, minimum 115,057 per update, zero updates or microbatches without an eligible row. Aggregate receipt `E:\\Tensor64\\sco339_eval_20261101\\UNCLEAN_J4_COVERAGE_CPU_V1.json`, SHA-256 `9eefc512c2805e81fd1c565188a622f09e898c68c3f24051e8c6f4c2ee092c94`; script `sco339/j4_validate_coverage_cpu.py`. This establishes input hash and mask counts for the candidate only, not actual gradient/dose, complete trainer semantics, second-seed isolation, or trained results. No GPU job or teacher scoring was performed for this check.
'''
(p/'prereg_coverage_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body']+extra,'baseRevisionId':d['latestRevisionId']}))
