"""Convert the sealed ARL set to incumbent job-29 continuation prompts.

Only the short opening is emitted; the reference ending stays sealed. The
job-29 review runner supplies the 96-token story cap and t75 sampler.
"""
import argparse
import json
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import INSTRUCTION
from experiments.g2b_sft_design.retro_run.d640.audit_incumbent_ce_geometry import TOKENIZER
from experiments.g2b_sft_design.retro_run.d640.score_blind_arl import receipted_bytes
from experiments.g2b_sft_design.retro_run.d640.story_opening import split_opening
from experiments.g2b_sft_design.sft_open import trusted_base_identity
from experiments.g2b_sft_design.templates import load_tokenizer, text_ids

PANEL_SHA = '2cad69920bdaeb4384ad44a6caad1ccfbabd28f26cc1d810993722611f711616'


def gate_rows(rows, tok):
    if len(rows) != 60:
        raise ValueError('expected all 60 ARL rows')
    result, seen = [], set()
    for row in rows:
        rid = row['source_record_id']
        if (not isinstance(rid, str) or not rid or rid in seen or
                row['source'] != 'ARL-Creative-Visual-Storytelling'):
            raise ValueError('invalid or duplicate ARL source id')
        seen.add(rid)
        opening, _ = split_opening(tok, row['text'])
        question = INSTRUCTION + opening
        # job-29 uses BOS, USER, text, EOT, ASSISTANT (four control tokens).
        if 4 + len(text_ids(tok, question)) + 96 > 256:
            raise ValueError('opening and production story cap exceed job-29 context')
        result.append({'id': rid, 'question': question, 'neutral_reference': '',
                       'topic_class': 'story', 'topic': 'continuation', 'answer_cap_tokens': 96})
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--panel', type=Path, required=True)
    ap.add_argument('--panel-receipt', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--tokenizer-receipt', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    payload, sha = receipted_bytes(args.panel, args.panel_receipt)
    if sha != PANEL_SHA:
        raise ValueError('unexpected sealed panel receipt')
    trusted_base_identity(args.tokenizer, TOKENIZER, args.tokenizer_receipt)
    rows = gate_rows([json.loads(line) for line in payload.splitlines() if line.strip()],
                     load_tokenizer(args.tokenizer))
    trusted_base_identity(args.tokenizer, TOKENIZER, args.tokenizer_receipt)
    args.out.mkdir(mode=0o700)
    with (args.out / 'gate.jsonl').open('x', encoding='utf8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    (args.out / 'fixed95-empty.jsonl').touch(exist_ok=False)


if __name__ == '__main__':
    main()
