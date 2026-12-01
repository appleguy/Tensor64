import json
from pathlib import Path
p=Path(__file__).parent;d=json.loads((p/'prereg_live_followup.json').read_text())
extra=r'''

## Timing and matched-KD preparation — HOST / UNCLEAN

The live CE arm logs every update with cumulative `elapsed_s`: step 3 was 15.1194 s and step 8 was 40.6640 s, about 5.11 s per update over that five-step interval. This is an early observation, not a total-runtime guarantee. Derive each CE interval from adjacent `elapsed_s`; the KD path already logs `step_seconds` on every update when `--log-every 1` is used. The prior KD run's sparse logs include both 34–45 s early updates and 3.4–3.8 s later updates; the transition was not observed at per-step granularity and must not be assumed for this run.

Prepared, but did not launch, `sco339/UNCLEAN_j4_kd_supervisor_v1.py`, SHA-256 `fb323ddf8619006fa3d15ffc9a1e448f784de8d5388393efe16ce96f039a5edd`. It derives the seed-1996 KD arm from the frozen draft, refuses to start unless the matching CE supervisor reports a successful final checkpoint and lease release, and binds KD to the CE initialization hash. It needs a fresh admission and canonical lease, and its new CE-gate logic needs negative tests before use. GPU2 is an optional separately admitted device replication only after the GPU1 pair has measured timing; do not pool it with GPU1 or displace another lease. The corrected `sco339/text_repetition_audit_v2.py` labels the receipt from the supplied CE or KD arm; the older v1 KD label defect does not change the recorded 17/20 KD count. All UNCLEAN residuals above apply.
'''
(p/'prereg_followup_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body']+extra,'baseRevisionId':d['latestRevisionId']}))
