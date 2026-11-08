"""Compile completed same-family P2 factory pairs for screening, never admission."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from experiments.convention_curriculum_v1 import forge
from experiments.convention_curriculum_v1.select_p2_qa_sources_v1 import ROOT as P2_ROOT, RECEIPT_SHA, TRAIN_SHA, extract, file_sha
from experiments.convention_curriculum_v1.compile_qa_diagnostic_v1 import PRIVATE, TOKENIZER, TOKENIZER_SHA, sha
from experiments.g2b_sft_design.templates import EOS, IGNORE, chat, load_tokenizer, text_ids


class PairQuestionMismatch(ValueError):
    """A quality rejection, not a source or receipt integrity error."""


def compile_unit(unit, bundles, calls, tok, call_context="owner-rules-injected"):
    if len(bundles) != 2:
        raise ValueError('both reviewed styles required')
    source = unit['source']
    doc = source['p2']['doc_id']
    if source['source_id'] != doc or source['role'] != 'train' or source['fixture_only'] or not source['approved_for_training'] or sha(source['text'].encode()) != source['source_sha256']:
        raise ValueError('invalid source binding')
    for b in bundles:
        packet = b['drafts']['packet']
        if packet['sources'] != [source] or packet['role'] != 'train':
            raise ValueError('review packet does not match bound source')
        # Re-run all review acceptance checks, including hash binding and rubric.
        forge.accept_reviews(b['drafts'], {'reviews': b['reviews']}, b['reviewer'])
    accepted = forge.validate_export_bundles(bundles)
    by_id = {c['candidate_id']: c for c, _ in accepted}
    neutral = {c['candidate_id']: c for c in bundles[0]['drafts']['candidates'] if c['candidate_id'] in by_id}
    rows, paired = [], set()
    for u in bundles[1]['drafts']['candidates']:
        if u['candidate_id'] not in by_id:
            continue
        parent = u['parent_candidate_id']
        if parent not in neutral or parent in paired or u['style'] != 'ultra':
            raise ValueError('unmatched or repeated Ultra parent')
        n = neutral[parent]
        if n['style'] != 'plain' or n['messages'][0] != u['messages'][0]:
            raise PairQuestionMismatch('paired visitor question mismatch')
        pair_rows = []
        for voice, c in (('neutral', n), ('ultra', u)):
            if c['role'] != 'train' or c['source_ids'] != [doc] or c['source_shas'] != {doc: source['source_sha256']}:
                raise ValueError('candidate source mismatch')
            turns = [[m['role'], m['content']] for m in c['messages']]
            if [t[0] for t in turns] != ['user', 'assistant']:
                raise ValueError('expected single-turn pair')
            if voice == 'ultra':
                turns.insert(0, ['system', bundles[1]['drafts']['packet']['system_prompt_for_student']])
            x, y = chat(tok, turns, max_tokens=256)
            count = len(text_ids(tok, turns[-1][1]))
            if y[-1] != EOS or sum(v != IGNORE for v in y) != count + 1:
                raise ValueError('assistant mask mismatch')
            pair_rows.append({'record_id': c['candidate_id'], 'pair_id': parent, 'voice': voice,
                'role': 'TRAIN', 'source_family': source['p2']['source_family'], 'p2_doc_ids': [doc],
                'source_sha256': source['source_sha256'], 'fact_cluster': source['fact_cluster'],
                'candidate_sha256': c['candidate_sha256'], 'critic_family': 'same-family',
                'accepted_for_training': False, 'call_context': call_context, 'call_context_capture': 'nar-manifest; provider-bound-unverified', 'turns': turns, 'input_ids': x, 'labels': y,
                'supervised_tokens': count + 1, 'model_calls': calls})
        rows.extend(pair_rows)
        paired.add(parent)
    return rows


def unit_call_context(root, unit_id, expected_calls):
    manifests = []
    for path in (root / 'units' / unit_id).rglob('calls/*/receipt.json'):
        journal = path.parent / 'nar-receipt' / 'receipt.jsonl'
        with journal.open() as f:
            manifest = json.loads(f.readline())
        receipt = json.loads(path.read_bytes())
        if (manifest.get('phase') != 'manifest' or manifest.get('sandbox') != 'read-only' or
                manifest.get('webSearch') != 'disabled' or manifest.get('model') != receipt['model'].removeprefix('codex/') or
                manifest.get('workspace') != receipt['isolation']['working_directory'] or
                sha(manifest.get('prompt', '').encode()) != receipt['prompt_sha256'] or
                manifest.get('providerBoundCapture') != 'unverified'):
            raise ValueError('NAR context manifest does not bind the call')
        if receipt not in expected_calls:
            raise ValueError('call receipt missing from run report')
        manifests.append(manifest.get('injectedContext'))
    if len(manifests) != len(expected_calls) or not manifests:
        raise ValueError('call receipt/context count mismatch')
    if all(m == 'none' for m in manifests):
        return 'no-guidance-reported'
    if all(m in {'none', 'guidance'} for m in manifests) and 'guidance' in manifests:
        return 'owner-rules-injected'
    raise ValueError('mixed or unknown call context')

def verify_p2_sources(units):
    if file_sha(P2_ROOT / 'receipt.json') != RECEIPT_SHA or file_sha(P2_ROOT / 'TRAIN.jsonl') != TRAIN_SHA:
        raise ValueError('P2 receipt or TRAIN hash mismatch')
    receipt = json.loads((P2_ROOT / 'receipt.json').read_bytes())
    if receipt['admission_verdict'] != 'PASS' or receipt['output_files']['TRAIN.jsonl']['sha256'] != TRAIN_SHA:
        raise ValueError('P2 receipt does not bind TRAIN')
    wanted = {u['source']['p2']['doc_id']: u['source'] for u in units}
    if len(wanted) != len(units):
        raise ValueError('duplicate P2 document')
    with (P2_ROOT / 'TRAIN.jsonl').open() as f, (P2_ROOT / 'TRAIN.utf8.bin').open('rb') as store:
        for line in f:
            row = json.loads(line)
            if row['doc_id'] not in wanted:
                continue
            source = wanted.pop(row['doc_id'])
            passage = extract(row, store)
            if row['rights'].get('private_research_only_release_unreviewed') is not False:
                raise ValueError('P2 source rights invalid')
            for key in ('doc_id', 'source_family', 'topic_class', 'document_sha256', 'document_offset', 'document_length', 'excerpt_start', 'excerpt_end'):
                if source['p2'][key] != passage[key]:
                    raise ValueError('P2 source identity mismatch: ' + key)
            if source['text'] != passage['excerpt'] or source['source_sha256'] != passage['excerpt_sha256']:
                raise ValueError('P2 excerpt mismatch')
            if not wanted:
                break
    if wanted:
        raise ValueError('P2 document not in pinned TRAIN')

def compile_run(plan_path, run_root):
    plan_path, run_root = Path(plan_path), Path(run_root)
    data = plan_path.read_bytes()
    plan = json.loads(data)
    report = json.loads((run_root / 'run-report.json').read_bytes())
    if report['plan_sha256'] != sha(data) or plan['route_binding']['author']['family'] != 'gpt' or plan['route_binding']['critic']['family'] != 'gpt':
        raise ValueError('plan or same-family route mismatch')
    if sha(TOKENIZER.read_bytes()) != TOKENIZER_SHA:
        raise ValueError('tokenizer hash mismatch')
    units = {u['unit_id']: u for u in plan['units']}
    completed = [r for r in report['unit_results'] if r['outcome'] == 'critic_accepted_unclean']
    if completed:
        verify_p2_sources([units[r['unit_id']] for r in completed])
    tok = load_tokenizer(TOKENIZER)
    contexts = {r['unit_id']: unit_call_context(run_root, r['unit_id'], r['call_receipts']) for r in completed}
    run_context = 'owner-rules-injected' if 'owner-rules-injected' in contexts.values() else 'no-guidance-reported'
    rows = []
    for result in report['unit_results']:
        if result['outcome'] != 'critic_accepted_unclean':
            continue
        if result['critic_family'] != 'same-family':
            raise ValueError('review class mismatch')
        bundles = [json.loads(Path(b['reviewed_path']).read_bytes()) for b in result['bundles']]
        try:
            unit_rows = compile_unit(units[result['unit_id']], bundles, result['call_receipts'], tok, run_context)
        except PairQuestionMismatch as exc:
            print(f"compiler held unit {result['unit_id']}: {exc}", file=sys.stderr)
            continue
        rows.extend(unit_rows)
    if not rows:
        raise ValueError('no completed paired units')
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    out = a.out_dir.resolve()
    if not out.is_relative_to(PRIVATE) or out == PRIVATE:
        raise ValueError('output must be under Tensor64-Private')
    rows = compile_run(a.plan, a.run_root)
    out.mkdir(parents=True, exist_ok=True)
    source = out / 'pilot-source.jsonl'
    with source.open('x') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    manifest = {'version': 1, 'role': 'TRAIN', 'phase': 'sft', 'train_source_families': sorted({r['source_family'] for r in rows}),
                'sources': [{'source_id': 'p2-qa-pilot', 'path': source.name, 'sha256': sha(source.read_bytes()), 'kind': 'chat'}]}
    path = out / 'pilot-manifest.json'
    with path.open('x') as f:
        json.dump(manifest, f, indent=2, sort_keys=True); f.write('\n')
    print(json.dumps({'manifest': str(path), 'manifest_sha256': sha(path.read_bytes()), 'pairs': len(rows)//2,
                      'supervised_tokens': sum(r['supervised_tokens'] for r in rows), 'status': 'UNADMITTED_SAME_FAMILY'}))

if __name__ == '__main__':
    main()
