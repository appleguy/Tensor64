import json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'prereg_live_launch.json').read_text())
extra=r'''

## First J4 arm launched — HOST / UNCLEAN

At 2026-11-02 00:44:14 UTC the supervisor captured fresh read-only admission: GPU1 `GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9`, 65 MiB used, 0% utilization, 450 W policy, no qualifying fatal WHEA/Display/nvlddmkm events in the absolute rolling 24 hours, both checked queues empty, pause absent, E: 1,146,604,318,720 bytes free and free physical RAM 71,700,848 KiB. Admission `E:\Tensor64\sco339_j4_20261102\SUPERVISOR_CE1996_V1\UNCLEAN_ADMISSION.json`, SHA-256 `957a9289463335bb5186c347d62cf5ae324177e01fad2936a12c220ae5606f81`; policy SHA `ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105`. Supervisor atomically acquired and read back canonical GPU1 holder `SCO-339-J4-CE1996-GPU1-20261102-V1` and started child PID 144332; active receipt SHA `e286db1a45ecf038743915d4b7600f188cc8adf93ba49ce7e981df8cf4a0e2ec`. This is CE seed 1996 only, first update not yet verified; no KD or second seed has run. The 3h55 lease deadline is 2026-11-02 04:39:13 UTC; supervisor asks the trainer to save and stop at a step boundary for deadline, shared pause, or 40 GiB disk floor. Resume remains disabled pending CUDA RNG proof; a partial arm cannot be interpreted as a completed pair.

Supervisor `sco339/UNCLEAN_j4_ce_supervisor_v1.py` SHA-256 `dafff8b6a85fdae8062a6e15c66a321bea378bb1252ddddf36b5cfe6a0348500`; six CPU simulated control tests in `sco339/test_j4_supervisor_cpu.py` cover held lease, failed post-lease recheck, failed child spawn, normal release, disk stop request and retention with other GPU compute. They do not prove Windows atomic lease behavior or real stop latency; the supervisor reuses the v11 WRX canonical exclusive lease implementation. The full residual list above applies; protect the running child, do not duplicate it, and collect actual first/steady step times, progress, checkpoint, exit and lease-release evidence before disposition.
'''
(p/'prereg_launch_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body']+extra,'baseRevisionId':d['latestRevisionId']}))
