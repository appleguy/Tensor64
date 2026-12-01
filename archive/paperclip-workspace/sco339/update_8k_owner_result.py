import json
from pathlib import Path

root = Path(__file__).parent
doc = json.loads((root / 'report_current_8k.json').read_text())
addition = '''

## 2026-11-02 — 8K text control, HOST / UNCLEAN

The owner verified that the original GPU2 control exited 0 with 40 continuations and its canonical lease read back free at 01:06:30 UTC. Output SHA-256 `132650efd388400760ee04d4aca2bddb2a2b31c922c60bcaff74a2b4e9ab06942`; exit receipt SHA-256 `c01029f0b9b5c6401e2faa02db61af709a0dcac8520de474cc754c039d22bb84`. The source diff added only BASE8K as an arm choice. Owner's CPU aggregate `E:\\Tensor64\\sco339_eval_20261101\\8K_GENERATION_AUDIT_20261101\\8K_CE_KD_AGGREGATE_V1.json`, SHA-256 `268f848197cacb1f09c49a7c71dd1f38266d08ad3db0ccad69b8b865e3a9d14c`, is backed by Tensor64 commit `1ded116c` and four reported tests.

Severe 4-gram repetition (at least half of windows repeated) for greedy: CE 16/20, partial KD 17/20, 8K 20/20; greedy end-of-sequence (EOS): 4/20, 3/20, 0/20. At temperature 0.7, severe repetition: 0/20, 0/20, 3/20; EOS: 9/20, 8/20, 3/20. The 8K checkpoint had 2,999,975,936 training positions versus 200,015,872 per 16K arm, with different architecture and tokenizer. These are descriptive observations, not a causal tokenizer or exposure comparison. Its lower selection bits per byte did not translate to better greedy completion on this panel; exposure alone is not established as a remedy.

The generator uses raw prompts without a chat template. Source inspection of the J4 training sampler shows randomly sampled contiguous next-token windows and an EOS-separated persona path, not proof of the realized EOS frequency or of instruction-response boundary coverage in the replay. Further inspect aggregate train-role target frequency and repetition without reading or scoring Stage B or lockbox. Preserve the live J4 pair and its preregistration. Original comparison above is historical where it says KD or 8K text is pending; this entry supersedes those status statements.

Residuals: 178 train and 4 validation legacy hits unresolved; 297 train and 2 selection lexical candidates excluded without independent disposition; semantic, near-duplicate, source-family and all-turn audits incomplete. No clean-data claim.

Wiki summary: All three students exhibit repetitive greedy text on the same 20 prompts, including the 8K model despite its lower selection bits per byte and much greater training exposure. Different model and training conditions prevent attributing the result to tokenizer or exposure alone. Evidence: this entry and the owner's aggregate and source commit above.
'''
payload = {'title':doc['title'],'format':'markdown','body':doc['body']+addition,'baseRevisionId':doc['latestRevisionId']}
(root/'report_8k_owner_put.json').write_text(json.dumps(payload),encoding='utf-8')
