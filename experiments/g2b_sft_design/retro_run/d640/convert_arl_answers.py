"""Convert job-29 answer records to tapes for the blinded ARL packet."""
import argparse
import json
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import INSTRUCTION
from experiments.g2b_sft_design.retro_run.d640.blind_arl_story import read


def convert(gate, answers):
    if len(gate) != 60 or len(answers) != 60:
        raise ValueError('expected all 60 gate and answer rows')
    result = []
    for item, row in zip(gate, answers):
        question = item['question']
        if (not question.startswith(INSTRUCTION) or row['id'] != item['id'] or
                row['question'] != question or row['cap'] != 96 or item['answer_cap_tokens'] != 96 or
                row['stop'] not in ('eos', 'eot', 'cap') or
                type(row['n_tokens']) is not int or not 1 <= row['n_tokens'] <= 96 or
                not isinstance(row['answer'], str)):
            raise ValueError('generation is not bound to the requested ARL gate')
        result.append({'id': row['id'], 'opening': question[len(INSTRUCTION):],
                       'text': row['answer'], 'stop': row['stop'], 'tokens': row['n_tokens']})
    if len({row['id'] for row in result}) != 60:
        raise ValueError('duplicate ARL answer IDs')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gate', type=Path, required=True)
    ap.add_argument('--answers', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    output = convert(read(args.gate), read(args.answers))
    with args.output.open('x', encoding='utf8') as f:
        for row in output:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
