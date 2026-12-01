import json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'prereg_live_smoke.json').read_text())
extra=r'''

## CPU trainer integration and source inventory — HOST / UNCLEAN

The pinned candidate trainer completed one CE and one KD optimizer update on a tiny, fabricated model/replay and fabricated sharded teacher cache. Both initialized to the same state hash `ca1d3e9fff5e66937ff7b0fd4d05d2ae27518a1425dce265fecd00a3e05cd430`; the KD update logged one valid target at lambda 0.5, and its resulting checkpoint differed from CE in 12 tensors. A deliberately uncovered second KD update was refused before the optimizer update: its progress contains only step 1 and no final checkpoint. A deliberately corrupt synthetic `val.npz` remained unopened. CUDA was uninitialized. Integration receipt `E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_TRAINER_SMOKE_CPU_V1.json`, SHA-256 `90e3629d8d69b2b6cf80f34d1a7061e191f144f40740761e5f662193c93f2be5`; independent checkpoint postcheck `UNCLEAN_J4_SMOKE_POSTCHECK_V1.json`, SHA-256 `7f722810729289d3adb3c9c6ffff02e6837623fcefe624f7c5285b4ad6fa64a7`. This is a synthetic integration test, not champion-size training, proof of GPU fit, throughput, all-update gradient, or a quality result.

All 28 historical SCO-228 source-file pins matched on WRX; the same read-only check inventories 25 Python source files, `E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_SOURCE_PINS_V1.json`, SHA-256 `e44cd2de7ba8909fb1116faaa7330c2fe890a8b44b25784a0c3cc70a079c96a0`. This static inventory does not establish the entire dynamic dependency closure, Python-package versions, or immutability at launch; bind and recheck the actual executed closure and runtime before launch.

Next: finish actual-arm launch bindings, including explicit non-persona mix (the trainer default can generate a persona corpus even under replay), starting-state and replay-index receipts for each real arm, log-every-update dose and pre-step finite guards, no protected validation access, staged checkpoint/resume and deadline handling, and measured representative GPU runtime under fresh admission and lease. No production J4 step or GPU claim has run. Retain the synthetic fixture and receipts with the issue; remove only after its evidence-retention disposition permits it. The UNCLEAN residual list above applies to all results.
'''
(p/'prereg_smoke_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body']+extra,'baseRevisionId':d['latestRevisionId']}))
