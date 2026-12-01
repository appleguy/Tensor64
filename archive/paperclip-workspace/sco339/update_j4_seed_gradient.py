import json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'prereg_live_seed.json').read_text())
extra=r'''

## Further CPU readiness — HOST / UNCLEAN

The CPU-only direct model-construction test produced identical state hashes for repeated initialization with seed 1996 (`82e3c51977c582a51e7c94d5dbdc27d124120a1e0d1673a4af2badc3ef0c406b`) and separately with 1997 (`3f34a1b42e627c042ecdee7aa6ce9eddf233683c7318c65961234447981b2b5e`). The first replay batch hash was the same under both seeds (`0b65b16ffce90d773ba9a12ca35127afd1f90a68d3419a2ef552b904a88887ed`); CUDA was uninitialized. Receipt `E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_SEED_CPU_V1.json`, SHA-256 `045619c3a0327381958799c5f6577c9c2755b0a2d162e20a0d8aa4c6ebe48250`. This tests direct model construction, not the entire trainer, optimizer, stochastic stream, or seed binding at launch.

The original cache reader rejected a deliberately changed replay input. On eight actual train-role teacher-target rows with synthetic logits, the original KD loss at lambda 0.5 had finite loss and a nonzero gradient difference from CE (L2 0.180456). CUDA was uninitialized. Receipt `E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_GRADIENT_CPU_V1.json`, SHA-256 `f247c2449b12734d669a8aac1ba25769c09776033d92fde6631a404f90861e69`; script SHA-256 `82658f4895e7004f397d14b4a1712fdd485f989df595a37f150cce4781113130`. These are representative loss tests, not a trained model step or proof of realized dose in all updates.

The original trainer opens `val.npz` and unconditionally validates at its final step, so it cannot be used unchanged without resolving validation-role provenance. A task-owned candidate `sco339/UNCLEAN_j4_train_v1.py`, SHA-256 `91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262`, is generated only from the pinned trainer and disables replay validation, adds a per-update KD target/contribution check before the optimizer step, and checks finite loss and gradient before updating. Its isolated CPU KD-guard tests accepted valid targets and refused zero targets, zero lambda, zero KD contribution and NaN: `E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_GUARD_TEST_CPU_V1.json`, SHA-256 `ee01ce65083b56dc8cf2929956feb130ba58107057833fb31a43ab672055b8a5`. This is a candidate, not an end-to-end trainer validation; it has not trained a student. All residuals stated above apply to these receipts and scripts.

Remaining before a lease: test both CE and KD through a real CPU trainer step with isolated non-protected data, verify same starting state and actual replay index, check guard placement and all relevant finite conditions, pin full source closure and runtime command, freeze scoring/bootstrap implementation, measure representative step time under proper fresh resource admission, and use a supervised atomic lease. Preserve all live jobs. No J4 GPU work has run.
'''
(p/'prereg_seed_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body']+extra,'baseRevisionId':d['latestRevisionId']}))
