import json
from pathlib import Path
p=Path(__file__).parent;d=json.loads((p/'prereg_live_headroom.json').read_text())
old='only KD cache/lambda changes.'
new=('KD cache/lambda changes; for the predeclared memory amendment below, KD also uses a position-chunked head, while CE retains its already-running dense head.')
if d['body'].count(old)!=1:raise ValueError('revision or anchor changed')
extra=r'''

## Pre-KD head-memory amendment — HOST / UNCLEAN

The CE arm reached step 105 with 0 nonfinite values and reported a peak of 24.11 decimal GB allocated (`torch.cuda.max_memory_allocated()/1e9`, about 22.45 GiB). The GPU system view reported about 24,085 MiB in use on a 24 GiB-class card. Allocated and system-used numbers are different measurements; neither is a guarantee of headroom. Dense KD additionally constructs several full-vocabulary FP32 tensors: one 32 x 256 x 16,384 FP32 tensor alone is 512 MiB, so the unchunked KD path has a material OOM risk even though CE is still running.

Before KD launch, amend the original “only KD cache/lambda changes” implementation constraint: choose the existing position-chunked head with `--kd-head-chunk-size 256` on KD. Its chunk-local 256 x 16,384 FP32 plane is 16 MiB instead of 512 MiB, but its backward still uses a full head and gradient, so this is not proof of fit. The same model, initialization, teacher targets, per-position objective, seed, replay, schedule and optimizer remain intended; the CE path remains dense. This creates an implementation/numerical confound: document the different head, measured GPU memory and any CUDA divergence, and do not claim bitwise trajectory equivalence. If it OOMs or changes the objective, preserve the failure and do not auto-repeat.

The pinned existing `kd_chunked_head_v1.py` (`d61ae53f8b5e1e7e7d7eb8d039b48c140765266e3342b3ea88ce93d5b96c5ab2`) passed the repository's eight synthetic CPU cases (tied/factorized head, QAT on/off, lambda 0 and 0.37): exact loss and parameter gradients, including two-microbatch accumulation. WRX output `E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_CHUNKED_CPU_TEST_V1.stdout.json`, SHA-256 `ee49a3cbc6e2d2f10079e349f2a076ca20ccc563b3556c4c08e344de2ea51a56`. CPU fixtures do not establish CUDA/BF16 equivalence or actual memory savings. The prepared KD supervisor v2 is `sco339/UNCLEAN_j4_kd_supervisor_v2.py`, SHA-256 `fb05baeeddb4f51f595fcad8069e365131daef8dbae9c17ac7ada6eeea851073`. It still requires the CE to finish, fresh admission, canonical lease, and launch validation. No KD training has started.

The owner's separate 8K generation owns the GPU2 opportunity. Do not duplicate it; any optional GPU2 replication waits for its own free lease and fresh admission. All residuals above apply.
'''
(p/'prereg_headroom_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body'].replace(old,new)+extra,'baseRevisionId':d['latestRevisionId']}))
