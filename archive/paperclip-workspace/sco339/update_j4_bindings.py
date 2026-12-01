import json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'prereg_live_bindings.json').read_text())
extra=r'''

## J4 launch bindings draft — HOST / UNCLEAN

On WRX, read-only SHA-256 checks matched the frozen replay input `x.npy` (`ce4d5c81b6aa329936eb5940c9717186bb44621ee449fd502ce117c3b1ff7dc0`), target `y.npy` (`27272cfac658637a055632d521292a15ba12acaaafe3d5d55a964c68feb9e5a6`), left context `left.npy` (`d2d99d6b47a3d254cf05bb130d49dcfcca081764724c2158fba8be29cdc87173`), tokenizer (`b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98`), architecture (`e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92`), and Python executable (`3638cd6a1236660910fe5e278994d309c073fb4bb49ee061f48bd4ccaaa0a191`). Recheck before launch; these are not fresh admission.

Four separate draft command specifications, same GPU1 order 1996 CE/KD then 1997 CE/KD, are `sco339/UNCLEAN_J4_ARM_SPECS_V1.json`, SHA-256 `14d15d5d24a4744699a8bdf41a3eaf682f718c1cc3d6d0a9fd3a015b9625d3cd`. `sco339/UNCLEAN_j4_bound_trainer_v1.py`, SHA-256 `522e5bd3b5bcd935ccb13e007dfca5abf65eec9404ae86df215f520ef375c7ad`, is a **draft, not yet end-to-end tested** entrypoint: it records the model initialization hash, makes KD require the matching CE hash, and checks the replay draw hash on both arms. It is intentionally fresh-start-only and refuses nonempty output paths; an interrupted run needs a separately validated resume route. Syntax compilation passed; this is not trainer, checkpoint-resume or supervisor integration proof.

Before launch, complete wrapper positive/negative integration tests, exact dynamic source/runtime binding, supervised fresh admission and lease, checkpoint/timeout/resume behavior, and receipt capture. Use a genuinely bounded one-GPU lease; protect existing jobs and do not restart an ambiguous arm. Measure real first and steady step times instead of accepting the speculative 20–25 minute estimate. No J4 GPU job or lease has been started. The UNCLEAN residual list above applies to every draft and receipt.
'''
(p/'prereg_bindings_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body']+extra,'baseRevisionId':d['latestRevisionId']}))
