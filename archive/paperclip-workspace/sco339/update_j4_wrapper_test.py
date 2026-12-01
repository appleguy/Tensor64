import json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'prereg_live_wrapper_test.json').read_text())
extra=r'''

## Bound-wrapper synthetic integration — HOST / UNCLEAN

A CPU test ran a variant of the draft wrapper with only synthetic paths, seed and dimensions substituted. CE and KD both completed a tiny update with identical initial-state hash; intentionally wrong paired weights and a changed replay draw were rejected. The original production wrapper hash was `522e5bd3b5bcd935ccb13e007dfca5abf65eec9404ae86df215f520ef375c7ad`, synthetic test variant `03dd33eef44adc10f526d3040c5492a6f4f594736681594397dd18ffb839e0d8`. Receipt `E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_BOUND_SMOKE_CPU_V1.json`, SHA-256 `53769b9215791a5ca3a9abb8e8024a895343df317fae733887bb911f249cd981`. This is not a run of the unchanged production wrapper or a GPU fit, admission, resume or quality result.

Resume caution: the underlying trainer saves and restores CPU PyTorch RNG and Python RNG, but inspection found no CUDA RNG-state save/restore in the checkpoint path. CUDA resume parity therefore remains unproven. The draft bound wrapper refuses nonempty output paths: do not silently restart or resume an interrupted arm. Build and validate a safe explicit resume route before relying on an interrupted arm as a matched result. Fresh current admission and canonical lease remain required for a GPU job. No production J4 training or lease was started. All UNCLEAN residuals above apply.
'''
(p/'prereg_wrapper_test_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body']+extra,'baseRevisionId':d['latestRevisionId']}))
