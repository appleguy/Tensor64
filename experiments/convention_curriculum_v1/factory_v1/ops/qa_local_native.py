"""Compile and qualify mixed historical Codex / local cross-family Q&A.
No historical receipts or corpus attestations are rewritten. This is distinct
from the frozen same-family compiler and qualification entrypoints.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import sys
from pathlib import Path

from experiments.convention_curriculum_v1 import compile_p2_qa_v1 as base
from experiments.convention_curriculum_v1 import qualify_p2_qa_v1 as base_quality
from experiments.convention_curriculum_v1.compile_qa_diagnostic_v1 import PRIVATE, sha
from experiments.g2b_sft_design import chat_leakage_receipt as leakage, chat_rights_receipt as rights
from experiments.g2b_sft_design.source_manifest import read_manifest
from experiments.g2b_sft_design.templates import load_tokenizer

# Model -> (catalog route, family, exact endpoint, wire model, token ceilings)
# Both historical DeepSeek and new Sabi receipts remain individually auditable.
LOCAL = {
    'local/deepseek-v4.1-flash': ('local/deepseek', 'deepseek',
        'http://127.0.0.1:19359/v1/chat/completions','deepseek',(4096,None)),
    'local/w680-sabi-noema': ('local/w680-sabi','qwen',
        'http://10.0.0.101:19129/v1/chat/completions','w680/sabi-noema-native',(12288,16384)),
    'local/glm-5.3-flash': ('local/glm','glm',
        'http://127.0.0.1:18086/v1/chat/completions','glm-5.3-flash',(4096,None)),
}

def request_sha(model, prompt, max_tokens=4096):
    # Accept the original unbounded request profile for already-in-flight
    # receipts, and the bounded profile for newly started requests. The SHA
    # still binds each exact wire payload.
    payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}]}
    if max_tokens is not None:
        payload['max_tokens'] = max_tokens
    body = json.dumps(payload, separators=(',', ':'), ensure_ascii=False)
    body = (body.replace('&', r'\u0026').replace('<', r'\u003c')
                .replace('>', r'\u003e').replace('\u2028', r'\u2028')
                .replace('\u2029', r'\u2029'))
    return sha(body.encode('utf-8'))


def verify_local_context(root, unit_id, expected_calls):
    dirs = sorted((root / 'units' / unit_id).glob('*/calls/*/receipt.json'))
    if len(dirs) != len(expected_calls) or not dirs:
        raise ValueError(f'local receipt count mismatch for {unit_id}')
    expected = [json.dumps(c, sort_keys=True) for c in expected_calls]
    author_models = {c['model'] for c in expected_calls if c.get('role') == 'author'}
    if len(author_models) != 1 or not author_models.issubset({
            'local/deepseek-v4.1-flash', 'local/w680-sabi-noema'}):
        raise ValueError('single local author model required per unit')
    author_family = LOCAL[next(iter(author_models))][1]
    seen = []
    for path in dirs:
        receipt = json.loads(path.read_bytes())
        intent = json.loads((path.parent/'intent.json').read_bytes())
        prompt = (path.parent/'prompt.txt').read_text()
        response = (path.parent/'response.json').read_bytes()
        role = receipt['role']
        model = receipt['model']
        if model not in LOCAL or role not in ('author','critic'):
            raise ValueError('unknown local call model or role')
        route, family, endpoint, wire_model, ceilings = LOCAL[model]
        if (role == 'author' and model not in author_models or
                role == 'critic' and model != 'local/glm-5.3-flash' or
                receipt['route'] != route or receipt['family'] != family or
                receipt['author_family'] != author_family or
                receipt['critic_family'] != 'cross-family' or
                receipt['endpoint'] != endpoint):
            raise ValueError('unbound local model/family/endpoint identity')
        if any(intent.get(k) != receipt[k] for k in
               ('model', 'route', 'family', 'author_family', 'critic_family',
                'role', 'prompt_sha256', 'output_schema_sha256')):
            raise ValueError('local call intent differs from receipt')
        allowed_hashes = [request_sha(wire_model,prompt,ceiling) for ceiling in ceilings]
        observed_hashes = receipt.get('request_sha256s') or [receipt['request_sha256']]
        if (sha(prompt.encode()) != receipt['prompt_sha256'] or
                sha((path.parent/'output-schema.json').read_bytes()) != receipt['output_schema_sha256'] or
                sha(response) != receipt['response_sha256'] or
                not observed_hashes or observed_hashes[0] != allowed_hashes[0] or
                observed_hashes != allowed_hashes[:len(observed_hashes)] or
                receipt['request_sha256'] != observed_hashes[-1]):
            raise ValueError('local prompt, response, schema or bounded request hash mismatch')
        iso = receipt['isolation']
        if not (iso['fresh_context'] and iso['web_search_disabled'] and
                iso['dynamic_tools_disabled'] and iso['provider_builtins_disabled'] and
                iso['sandbox'] == 'read-only' and iso.get('endpoint') == endpoint and
                iso.get('request_sha256') == receipt['request_sha256']):
            raise ValueError('local tool-free isolation attestation mismatch')
        seen.append(json.dumps(receipt, sort_keys=True))
    if sorted(seen) != sorted(expected):
        raise ValueError('local receipt not identical to saved run report')
    return 'no-guidance-reported'


def compile_mixed(plan_path, run_root):
    plan_path, run_root = Path(plan_path), Path(run_root)
    plan_data = plan_path.read_bytes()
    plan = json.loads(plan_data)
    report = json.loads((run_root/'run-report.json').read_bytes())
    if report['plan_sha256'] != sha(plan_data):
        raise ValueError('saved run report / immutable partition plan mismatch')
    if sha(base.TOKENIZER.read_bytes()) != base.TOKENIZER_SHA:
        raise ValueError('native tokenizer hash mismatch')
    transition_path = run_root/'route-transition.json'
    sabi_path = run_root/'route-transition-sabi.json'
    permitted_authors = set()
    for path,expected_author in ((transition_path,'local/deepseek-v4.1-flash'),
                                 (sabi_path,'local/w680-sabi-noema')):
        if not path.is_file():
            continue
        transition = json.loads(path.read_bytes())
        expected_route, expected_family, _, _, _ = LOCAL[expected_author]
        if (transition['schema'] != 't64-route-transition-v1' or
                transition['plan_sha256'] != sha(plan_data) or
                transition['from'] != plan['route_binding'] or
                transition['to']['author']['model'] != expected_author or
                transition['to']['author']['route'] != expected_route or
                transition['to']['author']['family'] != expected_family or
                transition['to']['critic'] != {
                    'model':'local/glm-5.3-flash','route':'local/glm','family':'glm'}):
            raise ValueError('local route transition mismatch: ' + path.name)
        permitted_authors.add(expected_author)
    if not permitted_authors and plan['route_binding']['author']['model'] in (
            'local/deepseek-v4.1-flash','local/w680-sabi-noema'):
        permitted_authors.add(plan['route_binding']['author']['model'])
    units = {u['unit_id']:u for u in plan['units']}
    completed = [r for r in report['unit_results'] if r['outcome']=='critic_accepted_unclean']
    if completed:
        base.verify_p2_sources([units[r['unit_id']] for r in completed])
    tok = load_tokenizer(base.TOKENIZER)
    rows = []
    for result in completed:
        unit_id = result['unit_id']
        review_class = result['critic_family']
        if review_class=='cross-family' and permitted_authors:
            authors = {c['model'] for c in result['call_receipts'] if c['role']=='author'}
            if not authors or not authors.issubset(permitted_authors):
                raise ValueError('reviewed author does not match recorded route transition')
            context = verify_local_context(run_root, unit_id, result['call_receipts'])
            capture = 'local-one-user-no-tools; request-and-receipt-sha256'
        elif review_class=='same-family':
            context = base.unit_call_context(run_root, unit_id, result['call_receipts'])
            capture = 'nar-manifest; provider-bound-unverified'
        else:
            raise ValueError('unit review class or route transition mismatch')
        bundles = [json.loads(Path(b['reviewed_path']).read_bytes()) for b in result['bundles']]
        try:
            unit_rows = base.compile_unit(units[unit_id],bundles,result['call_receipts'],tok,context)
        except base.PairQuestionMismatch as exc:
            print(f"compiler held unit {unit_id}: {exc}",file=sys.stderr)
            continue
        for row in unit_rows:
            row['critic_family'] = review_class
            row['call_context_capture'] = capture
        rows.extend(unit_rows)
    if not rows:
        raise ValueError('no completed paired units')
    return rows


def compile_native(plan, root, out):
    rows = compile_mixed(plan, root)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    source=out/'pilot-source.jsonl'
    with source.open('x') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
    manifest={'version':1,'role':'TRAIN','phase':'sft',
              'train_source_families':sorted({r['source_family'] for r in rows}),
              'sources':[{'source_id':'p2-qa-pilot','path':source.name,
                          'sha256':sha(source.read_bytes()),'kind':'chat'}]}
    path=out/'pilot-manifest.json'
    with path.open('x') as f:
        json.dump(manifest,f,indent=2,sort_keys=True);f.write('\n')
    return {'manifest':str(path),'manifest_sha256':sha(path.read_bytes()),
            'pairs':len(rows)//2,'supervised_tokens':sum(r['supervised_tokens'] for r in rows),
            'review_classes':sorted({r['critic_family'] for r in rows}),'status':'UNADMITTED_SCREEN_REQUIRED'}


def qualify_native(plan,root,manifest,digest,out):
    original=read_manifest(manifest,digest,'TRAIN',allow_unaccepted=True)
    records=original['records']
    expected=compile_mixed(plan,root)
    if [{k:v for k,v in row.items() if k not in ('source_id','kind')} for row in records] != expected:
        raise ValueError('manifest does not match locally recompiled provenance and Forge reviews')
    if any(r.get('accepted_for_training') is not False or
           r.get('call_context')!='no-guidance-reported' or
           r.get('critic_family') not in ('same-family','cross-family') for r in records):
        raise ValueError('unaccepted tool-free and unguided records only')
    if out.exists():
        raise ValueError('qualification output already exists')
    out.mkdir(parents=True,mode=0o700)
    screened=out/'screened-candidates.json'
    screen=leakage.build(manifest,digest,screened,out/'candidate-leakage.json',
                         base_quality.P2_ROOT,sys.argv[1:])
    if not screen['remaining_records']:
        raise ValueError('all candidates removed by lexical screen')
    screened_sha=sha(screened.read_bytes())
    rights_check=rights.build(screened,screened_sha,base_quality.P2_ROOT,sys.argv[1:])
    (out/'candidate-rights.json').write_text(json.dumps(rights_check,indent=2,sort_keys=True)+'\n')
    bad=[b for b in rights_check['offending_records'] if b['reasons']!=['not_accepted_for_training']]
    if bad:
        raise ValueError('rights check rejected source')
    survivors=read_manifest(screened,screened_sha,'TRAIN',allow_unaccepted=True)['records']
    selected=base_quality.select_complete_pairs(survivors)
    if not selected:
        raise ValueError('no complete pairs survived screening')
    source=out/'accepted-pairs.jsonl'
    with source.open('x') as f:
        for row in selected:
            row={k:v for k,v in row.items() if k not in ('source_id','kind')}
            row['accepted_for_training']=True
            f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
    source_obj=json.loads(Path(manifest).read_bytes())
    source_obj['sources']=[{'source_id':'p2-qa-accepted','path':source.name,'sha256':sha(source.read_bytes()),'kind':'chat'}]
    source_obj['train_source_families']=sorted({r['source_family'] for r in selected})
    provisional=out/'accepted-before-recheck.json'
    provisional.write_text(json.dumps(source_obj,indent=2,sort_keys=True)+'\n')
    final=out/'manifest.json'
    last=leakage.build(provisional,sha(provisional.read_bytes()),final,out/'leakage-receipt.json',
                       base_quality.P2_ROOT,sys.argv[1:])
    if last['status']!='PASS' or last['remaining_records']!=len(selected) or last['dropped_records']:
        raise ValueError('final leakage recheck failed')
    checked=rights.build(final,sha(final.read_bytes()),base_quality.P2_ROOT,sys.argv[1:])
    (out/'rights-receipt.json').write_text(json.dumps(checked,indent=2,sort_keys=True)+'\n')
    if checked['status']!='PASS':
        raise ValueError('final rights recheck failed')
    count_by_family={}
    for r in selected:
        count_by_family[r['critic_family']]=count_by_family.get(r['critic_family'],0)+1
    return {'manifest':str(final),'manifest_sha256':sha(final.read_bytes()),
            'pairs':len(selected)//2,'supervised_tokens':sum(r['supervised_tokens'] for r in selected),
            'selected_records_by_review_class':count_by_family,
            'screen_dropped_records':len(screen['dropped_records']),
            'status':'PASS'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['compile','qualify'])
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--manifest-sha256')
    a=p.parse_args()
    out=a.out_dir.resolve()
    if not out.is_relative_to(PRIVATE) or out==PRIVATE:
        raise ValueError('private output only')
    if a.action=='compile':
        result=compile_native(a.plan,a.run_root,out)
    else:
        if not a.manifest or not a.manifest_sha256:
            raise ValueError('qualification needs pinned manifest')
        result=qualify_native(a.plan,a.run_root,a.manifest,a.manifest_sha256,out)
    print(json.dumps(result,sort_keys=True))
if __name__=='__main__':
    main()
