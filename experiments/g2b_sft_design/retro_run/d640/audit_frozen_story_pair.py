"""Gate the short-opening pair against frozen rows and the real SFT loader."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import INSTRUCTION
from experiments.g2b_sft_design.retro_run.d640.rematch_short_story import (
    control_records, rows, select, story_records,
)
from experiments.g2b_sft_design.sft_open import batches, load_document_rows, load_documents, pack_documents, split
from experiments.g2b_sft_design.templates import load_tokenizer


def measure(path, tokenizer, batch, steps, seed):
    documents = load_documents(path, tokenizer, 512, objective='instruction')
    return measure_documents(documents, batch, steps, seed)


def measure_documents(documents, batch, steps, seed):
    train, val = split(documents, .05)
    packed, _ = pack_documents(train, {}, 512, 2, 'train')
    stream = batches(packed, batch, random.Random(seed))
    consumed = []
    for group in stream:
        if len(consumed) == steps:
            break
        consumed.append(group)
    if len(consumed) != steps:
        raise ValueError('requested steps exceed complete train batches')
    return {
        'records': len(documents), 'train_records': len(train), 'val_records': len(val),
        'train_windows': len(packed), 'available_updates': len(packed) // batch,
        'train_labels': sum(w['labels'] for w in packed),
        'consumed_labels': sum(w['labels'] for group in consumed for w in group),
        'buckets': dict(sorted(Counter(d['labels'] // 64 * 64 for d in train).items())),
    }


def build_memory_pair(frozen_story, frozen_control, incumbent, tok, batch=4, seed=1997):
    """Reconstruct both arms and gate the exact documents the trainer consumes."""
    if seed != 1997:
        raise ValueError('matched pair seed must be 1997')
    frozen_stories = rows(frozen_story)
    frozen_controls = rows(frozen_control)
    if len(frozen_stories) != 3911 or len(frozen_controls) != 3902:
        raise ValueError('frozen writer record count mismatch')
    stories = story_records(frozen_stories, tok)
    controls = select(stories, control_records(frozen_controls, rows(incumbent)), tok)
    if not all(r['turns'][0][1].startswith(INSTRUCTION) for r in stories):
        raise ValueError('story instruction missing')
    pair = {'story': stories, 'control': controls}
    documents = {arm: load_document_rows(records, tok, objective='instruction')
                 for arm, records in pair.items()}
    available = {}
    for arm, docs in documents.items():
        train, _ = split(docs, .05)
        packed, _ = pack_documents(train, {}, 512, 2, 'train')
        available[arm] = len(packed) // batch
    if not min(available.values()):
        raise ValueError('not enough windows for training')
    step_delta = abs(available['story'] - available['control']) / available['story']
    if step_delta > .01:
        raise ValueError('available update mismatch exceeds 1%')
    steps = min(available.values())
    story = measure_documents(documents['story'], batch, steps, seed)
    control = measure_documents(documents['control'], batch, steps, seed)
    full_delta = abs(story['train_labels'] - control['train_labels']) / story['train_labels']
    used_delta = abs(story['consumed_labels'] - control['consumed_labels']) / story['consumed_labels']
    if max(full_delta, used_delta) > .01:
        raise ValueError(f'post-pack label gate failed: full={full_delta} consumed={used_delta}')
    buckets = sorted(set(story['buckets']) | set(control['buckets']))
    report = {'story': story, 'control': control, 'batch': batch, 'seed': seed,
              'story_steps': steps, 'control_steps': steps, 'step_confound': False,
              'available_update_delta_fraction': step_delta, 'label_delta_fraction': full_delta,
              'consumed_label_delta_fraction': used_delta,
              'bucket_delta': {b: control['buckets'].get(b, 0) - story['buckets'].get(b, 0)
                               for b in buckets}}
    return pair, report


def audit(story_path, control_path, frozen_story, frozen_control, incumbent, tokenizer,
          batch=4, seed=1997, allow_step_confound=False):
    tok = load_tokenizer(tokenizer)
    expected_story = story_records(rows(frozen_story), tok)
    if rows(story_path) != expected_story:
        raise ValueError('short story records do not exactly reconstruct the frozen rows and split')
    pool = control_records(rows(frozen_control), rows(incumbent))
    expected_control = select(expected_story, pool, tok)
    if rows(control_path) != expected_control:
        raise ValueError('control does not match deterministic frozen hash-order selection')
    if not all(r['turns'][0][1].startswith(INSTRUCTION) for r in expected_story):
        raise ValueError('story instruction missing')
    # Derive the common budget from actual trainer packing, not builder estimates.
    def available(path):
        train, _ = split(load_documents(path, tok, 512, objective='instruction'), .05)
        packed, _ = pack_documents(train, {}, 512, 2, 'train')
        return len(packed) // batch
    su, cu = available(story_path), available(control_path)
    if not su or not cu:
        raise ValueError('not enough windows for training')
    step_delta = abs(su - cu) / su
    confounded = step_delta > .01
    if confounded and not allow_step_confound:
        raise ValueError('available update mismatch exceeds 1%; explicit fallback required')
    common = min(su, cu)
    story_steps, control_steps = (su, cu) if confounded else (common, common)
    story = measure(story_path, tok, batch, story_steps, seed)
    control = measure(control_path, tok, batch, control_steps, seed)
    full_delta = abs(story['train_labels'] - control['train_labels']) / story['train_labels']
    used_delta = abs(story['consumed_labels'] - control['consumed_labels']) / story['consumed_labels']
    if max(full_delta, used_delta) > .01:
        raise ValueError(f'post-pack label gate failed: full={full_delta} consumed={used_delta}')
    buckets = sorted(set(story['buckets']) | set(control['buckets']))
    return {'story': story, 'control': control, 'batch': batch, 'seed': seed,
            'story_steps': story_steps, 'control_steps': control_steps,
            'available_update_delta_fraction': step_delta, 'step_confound': confounded,
            'label_delta_fraction': full_delta, 'consumed_label_delta_fraction': used_delta,
            'bucket_delta': {b: control['buckets'].get(b, 0) - story['buckets'].get(b, 0)
                             for b in buckets}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('frozen-story', 'frozen-control', 'incumbent', 'tokenizer'):
        ap.add_argument('--' + name, type=Path, required=True)
    for name in ('story', 'control'):
        ap.add_argument('--' + name, type=Path)
    ap.add_argument('--in-memory', action='store_true')
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--seed', type=int, default=1997)
    ap.add_argument('--allow-step-confound', action='store_true')
    a = ap.parse_args()
    if a.in_memory:
        if a.story or a.control or a.allow_step_confound:
            ap.error('in-memory audit takes only frozen inputs and does not allow a step confound')
        _, report = build_memory_pair(a.frozen_story, a.frozen_control, a.incumbent,
                                      load_tokenizer(a.tokenizer), a.batch, a.seed)
    else:
        if not a.story or not a.control:
            ap.error('disk audit requires --story and --control')
        report = audit(a.story, a.control, a.frozen_story, a.frozen_control, a.incumbent,
                       a.tokenizer, a.batch, a.seed, a.allow_step_confound)
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
