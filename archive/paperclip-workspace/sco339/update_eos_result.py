import json
from pathlib import Path
p=Path(__file__).parent
d=json.loads((p/'report_current_eos.json').read_text())
text='''

## Train-role replay end-of-sequence audit — HOST / UNCLEAN

The hash-verified SCO-139 train-role manifest binds the SCO-165 replay arrays. A CPU-only aggregate scan of the 6,096 microbatches planned for J4 found 51,350 end-of-sequence (EOS, token 0) targets among 49,938,432 valid targets (0.1028%); 49,400 of 195,072 sampled rows contain at least one EOS target. SHA-256 over each full input row found 96 duplicate occurrences beyond the first among 195,072 rows. These are sampled-window occurrences, not unique documents, document-level repetition, near-duplicate or semantic overlap; EOS frequency alone does not establish whether the model learned an instruction-ending behavior or explain collapse. This scan does not include Stage B or lockbox and does not evaluate model output.

Receipt `E:\\Tensor64\\sco339_eval_20261101\\UNCLEAN_J4_TRAIN_EOS_AUDIT_V1.json`, SHA-256 `fa885305fe15dd8aad004e7e08a6f931eb97bacbbbd5887d8800c39c27ca588c`; script `sco339/j4_train_eos_audit_v1.py`, SHA-256 `6440b6d83ab7474ff1839587509302028a4b8f802781b34a1aae1f3bd054c408`. The audit validates manifest role and full x/y file hashes before scanning. Initial execution stopped on a mistyped manifest pin before reading arrays; the corrected pin matched and the one scan completed. No checkpoint was trained or evaluated for this audit.

UNCLEAN residuals remain: 178 train/4 validation legacy hits unresolved; 297 train/2 selection lexical exclusions lack independent disposition; semantic, near-duplicate, source-family and all-turn audits incomplete. This observation does not justify a clean-data claim.
'''
(p/'report_eos_put.json').write_text(json.dumps({'title':d['title'],'format':'markdown','body':d['body']+text,'baseRevisionId':d['latestRevisionId']}),encoding='utf-8')
