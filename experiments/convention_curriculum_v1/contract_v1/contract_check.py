#!/usr/bin/env python3
"""Verify the SCO-365 curriculum contract and derive its deficit matrix.

Reads CURRICULUM_SPEC_v1.json, SOURCE_FAMILY_REGISTRY_v1.json and ACCEPTED_LEDGER_v1.json.
`verify` checks pins, weights, concept graph, role/overlap/rights rules and that the committed
DEFICIT_MATRIX_v1.json equals a fresh recomputation. `--private` additionally rereads the private
native artifacts. No network, model, GPU, SC64 or lockbox access. Python 3.10+, stdlib only.
"""
from __future__ import annotations
import argparse
import array
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
KIT = HERE.parent
REPO = KIT.parents[1]
sys.path.insert(0, str(KIT))
import forge  # noqa: E402

FORMATS = ('prose', 'grounded_dialogue', 'persona_dialogue')
DIFFICULTIES = ('1', '2', '3')
ROLE_NAMES = {'train', 'inner_dev', 'selection', 'confirmation', 'lockbox'}
FAMILY_STATES = {'credited', 'candidate', 'held_overlap', 'dev_pilot_exploratory', 'held_out_of_panel'}
EDGE_STATUS = {'open', 'mitigated', 'resolved'}
FILES = {'spec': 'CURRICULUM_SPEC_v1.json', 'registry': 'SOURCE_FAMILY_REGISTRY_v1.json', 'ledger': 'ACCEPTED_LEDGER_v1.json'}
MATRIX_JSON, MATRIX_CSV = 'DEFICIT_MATRIX_v1.json', 'DEFICIT_MATRIX_v1.csv'


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(directory: Path = HERE) -> tuple[dict, dict, dict]:
    return tuple(forge.read_json(directory / FILES[k]) for k in ('spec', 'registry', 'ledger'))


def allocate(total: int, numerators: list[int]) -> list[int]:
    """Split total across weights with the largest-remainder rule; ties go to the earlier cell."""
    denominator = sum(numerators)
    exact = [total * n for n in numerators]
    base = [e // denominator for e in exact]
    order = sorted(range(len(numerators)), key=lambda i: (-(exact[i] % denominator), i))
    for i in order[:total - sum(base)]:
        base[i] += 1
    return base


def difficulty_pct(spec: dict, topic: str, fmt: str) -> dict:
    w = spec['weights']
    return w['difficulty_pct_topic_override'].get(topic) or w['difficulty_pct_by_format'][fmt]


def cell_keys(spec: dict) -> list[tuple[str, str, str]]:
    joint = spec['weights']['joint_topic_format_bp']
    return [(t, f, d) for t in spec['axes']['topics'] for f in FORMATS if joint[t][f] for d in DIFFICULTIES]


def targets(spec: dict, total: int | None = None) -> dict:
    total = spec['accounting']['initial_round_total_positions'] if total is None else total
    keys = cell_keys(spec)
    joint = spec['weights']['joint_topic_format_bp']
    nums = [joint[t][f] * difficulty_pct(spec, t, f)[d] for t, f, d in keys]
    return dict(zip(keys, allocate(total, nums)))


def acyclic(edges: dict[str, list[str]]) -> bool:
    state: dict[str, int] = {}

    def visit(n: str) -> bool:
        if state.get(n) == 1:
            return False
        if state.get(n) == 2:
            return True
        state[n] = 1
        ok = all(visit(m) for m in edges.get(n, []))
        state[n] = 2
        return ok
    return all(visit(n) for n in edges)


def persona_rules(spec: dict) -> list[tuple[dict, re.Pattern]]:
    out = []
    for rule in spec['persona_tests']['rules']:
        pattern = forge.BANNED_OUTPUT if rule['pattern'] == 'forge.BANNED_OUTPUT' else re.compile(rule['pattern'], re.I | re.M)
        out.append((rule, pattern))
    return out


def persona_lint(spec: dict, text: str, token_count: int | None = None) -> list[dict]:
    hits = [{'rule': r['id'], 'name': r['name'], 'action': r['action']} for r, p in persona_rules(spec) if p.search(text)]
    gate = spec['persona_tests']['length_gate']
    if token_count is not None and token_count > forge.LIMITS['max_answer_tokens']:
        hits.append({'rule': gate['id'], 'name': 'answer_token_limit', 'action': gate['action']})
    return hits


def check_spec(spec: dict, root: Path = REPO) -> list[str]:
    errs: list[str] = []
    w = spec['weights']
    axes = spec['axes']
    if set(axes['topics']) != forge.TOPICS:
        errs.append('spec topics differ from forge.TOPICS')
    if set(axes['formats']) != set(FORMATS):
        errs.append('spec formats differ from the three contract formats')
    if tuple(axes['difficulty']) != DIFFICULTIES:
        errs.append('difficulty axis must be 1,2,3')
    if 'difficulty' not in forge.RECORD_KEYS:
        errs.append('forge record schema lost the difficulty field')
    for key, value in spec['accounting']['per_row_limits'].items():
        forge_key = {'max_assistant_answer_tokens_raw': 'max_answer_tokens', 'max_raw_context_tokens': 'max_raw_context_tokens'}.get(key)
        if forge_key and forge.LIMITS[forge_key] != value:
            errs.append(f'per_row_limits {key} differs from forge.LIMITS')
    if sum(w['topic_bp'].values()) != 10000 or sum(w['format_bp'].values()) != 10000:
        errs.append('topic_bp and format_bp must each sum to 10000')
    joint = w['joint_topic_format_bp']
    for t in axes['topics']:
        if sum(joint[t].values()) != w['topic_bp'][t]:
            errs.append(f'joint row for {t} does not equal its topic_bp')
    for f in FORMATS:
        if sum(joint[t][f] for t in axes['topics']) != w['format_bp'][f]:
            errs.append(f'joint column for {f} does not equal its format_bp')
    for name, pct in list(w['difficulty_pct_by_format'].items()) + list(w['difficulty_pct_topic_override'].items()):
        if sum(pct.values()) != 100 or set(pct) != set(DIFFICULTIES):
            errs.append(f'difficulty mix {name} must be 1,2,3 summing to 100')
    families = spec['axes']['question_families']
    if len({q['name'] for q in families}) != len(families) or {str(q['difficulty']) for q in families} != set(DIFFICULTIES):
        errs.append('question_families must have unique names and cover difficulties 1,2,3')
    if round(sum(p['fraction_of_training'] for p in spec['phases']), 6) != 1.0:
        errs.append('phase fractions must sum to 1')
    cumulative = {f: round(sum(p['fraction_of_training'] * p[f] for p in spec['phases']), 6) for f in FORMATS}
    if {f: round(w['format_bp'][f] / 10000, 6) for f in FORMATS} != cumulative:
        errs.append(f'phase schedule cumulative mix {cumulative} differs from format_bp')
    for name, pin in spec['pins'].items():
        if isinstance(pin, dict) and pin['path'].startswith('experiments/'):
            path = root / pin['path']
            if not path.exists() or sha_file(path) != pin['sha256']:
                errs.append(f'pin {name} missing or hash drift: {pin["path"]}')
    pt = spec['persona_tests']
    if pt['contract_pin'] != spec['pins']['persona_contract']:
        errs.append('persona_tests contract_pin differs from pins.persona_contract')
    for asset in pt['assets']:
        path = root / asset['path']
        if not path.exists() or sha_file(path) != asset['sha256']:
            errs.append(f'persona asset {asset["id"]} missing or hash drift')
        elif asset['path'].endswith('.jsonl'):
            rows = forge.read_jsonl(path)
            counts = collections.Counter(r.get('kind') for r in rows)
            if len(rows) != asset['rows']:
                errs.append(f'persona asset {asset["id"]} row count differs')
            compatible = sum(counts[k] for k in asset['compatible_kinds'])
            if compatible != asset['compatible_rows']:
                errs.append(f'persona asset {asset["id"]} compatible_rows {compatible} != {asset["compatible_rows"]}')
            if set(asset['compatible_kinds']) | set(asset.get('excluded_kinds', {})) != set(counts):
                errs.append(f'persona asset {asset["id"]} kinds are not fully classified')
    ids = [r['id'] for r in pt['rules']] + [pt['length_gate']['id']]
    if len(ids) != len(set(ids)):
        errs.append('persona rule ids are not unique')
    try:
        persona_rules(spec)
    except re.error as exc:
        errs.append(f'persona rule pattern does not compile: {exc}')
    errs += check_concepts(spec, root)
    return errs


def check_concepts(spec: dict, root: Path) -> list[str]:
    errs: list[str] = []
    concepts = spec['concepts']
    byid = {c['id']: c for c in concepts}
    if len(byid) != len(concepts):
        errs.append('duplicate concept ids')
    graph = {}
    for c in concepts:
        if c['topic'] not in forge.TOPICS or c['level'] not in (1, 2, 3):
            errs.append(f'concept {c["id"]} has invalid topic or level')
        graph[c['id']] = list(c['requires'])
        for r in c['requires']:
            if r not in byid:
                errs.append(f'concept {c["id"]} requires unknown {r}')
            elif byid[r]['level'] > c['level']:
                errs.append(f'concept {c["id"]} level {c["level"]} below prerequisite {r} level {byid[r]["level"]}')
    if not acyclic(graph):
        errs.append('concept prerequisite graph has a cycle')
    seeds = forge.read_jsonl(root / spec['pins']['lesson_seeds']['path'])
    for s in seeds:
        c = byid.get(s['concept_id'])
        if c is None or c['topic'] != s['topic']:
            errs.append(f'lesson seed {s["concept_id"]} missing or wrong topic')
    added = spec['concept_additions']['from_registered_sources'] + list(spec['concept_additions']['from_persona_clauses'])
    if set(byid) != {s['concept_id'] for s in seeds} | set(added) or len(byid) != len(seeds) + len(added):
        errs.append('concepts are not exactly the lesson seeds plus declared additions')
    return errs


def creditable(spec: dict, rights_class: str) -> bool:
    return bool(spec['rights']['classes'][rights_class]['creditable'])


def check_registry(spec: dict, reg: dict, root: Path = REPO) -> list[str]:
    errs: list[str] = []
    concepts = {c['id']: c for c in spec['concepts']}
    families = {f['family_id']: f for f in reg['families']}
    if len(families) != len(reg['families']):
        errs.append('duplicate family ids')
    sources = {s['source_id']: s for s in reg['sources']}
    if len(sources) != len(reg['sources']):
        errs.append('duplicate source ids')
    edges = {e['id']: e for e in reg['overlap_edges']}
    open_families = {f for e in edges.values() if e['status'] == 'open' for f in e['a'] + e['b']}
    for f in families.values():
        if f['role'] not in ROLE_NAMES or f['credit_state'] not in FAMILY_STATES or f['rights_class'] not in spec['rights']['classes']:
            errs.append(f'family {f["family_id"]} has an invalid role, state or rights class')
        if f['kind'] not in forge.KINDS:
            errs.append(f'family {f["family_id"]} has an invalid kind')
        for cid in f['concept_ids']:
            c = concepts.get(cid)
            if c is None or c['topic'] != f['topic']:
                errs.append(f'family {f["family_id"]} concept {cid} unknown or in another topic')
            elif f['kind'] == 'reference' and c['macro_family'] != f['macro_family']:
                errs.append(f'family {f["family_id"]} macro_family differs from concept {cid}')
        if f['credit_state'] == 'credited':
            if f['role'] != 'train' or not creditable(spec, f['rights_class']) or f['family_id'] in open_families:
                errs.append(f'family {f["family_id"]} is credited but fails role, rights or open-edge rule')
        if f['credit_state'] == 'held_overlap' and f['family_id'] not in open_families:
            errs.append(f'family {f["family_id"]} is held_overlap without an open edge')
        if f['role'] != 'train' and f['credit_state'] in ('credited', 'candidate'):
            errs.append(f'family {f["family_id"]} is not train role but is creditable')
    group_role: dict[tuple, set] = collections.defaultdict(set)
    for s in sources.values():
        f = families.get(s['family_id'])
        if f is None:
            errs.append(f'source {s["source_id"]} has unknown family')
            continue
        if s['role'] != f['role']:
            errs.append(f'source {s["source_id"]} role differs from its family')
        if s['role'] in ('selection', 'confirmation', 'lockbox') or s.get('fixture_only'):
            errs.append(f'source {s["source_id"]} is an evaluation or fixture source in the training registry')
        if s['rights_class'] not in spec['rights']['classes']:
            errs.append(f'source {s["source_id"]} has an unknown rights class')
        group_role[('source_group', s['source_group'])].add(s['role'])
        group_role[('fact_cluster', s['fact_cluster'])].add(s['role'])
    for key, roles in group_role.items():
        if len(roles) > 1:
            errs.append(f'{key[0]} {key[1]} spans roles {sorted(roles)}')
    starter = {r['source_id']: r for r in forge.read_jsonl(root / spec['pins']['starter_sources']['path'])}
    for s in sources.values():
        if s['origin'] == 'starter_sources.jsonl':
            r = starter.get(s['source_id'])
            if r is None or any(r[k] != s[k] for k in ('source_sha256', 'source_group', 'fact_cluster', 'role', 'topic', 'kind')):
                errs.append(f'source {s["source_id"]} differs from starter_sources.jsonl')
    persona = sources.get('ultra-persona-contract-v1')
    if persona is None or persona['source_sha256'] != spec['pins']['persona_contract']['sha256']:
        errs.append('persona contract source hash differs from the PERSONA.md pin')
    macro_roles: dict[str, dict[str, set]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for f in families.values():
        if f['kind'] == 'reference':
            macro_roles[f['macro_family']][f['role']].add(f['family_id'])
    for macro, by_role in macro_roles.items():
        if len(by_role) > 1:
            span = set().union(*by_role.values())
            if not any(e['cross_role'] and e['status'] in ('open', 'mitigated') and span <= set(e['a'] + e['b']) for e in edges.values()):
                errs.append(f'macro_family {macro} spans roles {sorted(by_role)} without a declared open or mitigated edge')
    for e in edges.values():
        if e['status'] not in EDGE_STATUS:
            errs.append(f'edge {e["id"]} has invalid status')
        members = e['a'] + e['b']
        if any(m not in families for m in members):
            errs.append(f'edge {e["id"]} names an unknown family')
            continue
        spans = len({families[m]['role'] for m in members}) > 1
        if e['cross_role'] != spans:
            errs.append(f'edge {e["id"]} cross_role flag disagrees with the family roles')
    for a in reg['eval_assets']:
        if a['training_admission'] != 'FORBIDDEN':
            errs.append(f'eval asset {a["id"]} must be FORBIDDEN for training')
    roles = spec['roles']
    for name in ('selection', 'confirmation'):
        match = next(a for a in reg['eval_assets'] if a['role'] == name)
        if match['sha256'] != roles[name]['receipt_sha256'] or match['items'] != roles[name]['items']:
            errs.append(f'{name} receipt in registry differs from the spec')
    return errs


def check_ledger(spec: dict, reg: dict, ledger: dict) -> list[str]:
    errs: list[str] = []
    families = {f['family_id']: f for f in reg['families']}
    if ledger['tokenizer_sha256'] != spec['pins']['student_tokenizer_sha256']:
        errs.append('ledger tokenizer differs from the spec pin')
    batches = {b['batch_id']: b for b in ledger['batches']}
    if len(batches) != len(ledger['batches']):
        errs.append('duplicate ledger batch ids')
    for b in batches.values():
        if b['kind'] not in ('scoped_pilot', 'curated_export') or not isinstance(b['residual_flags'].get('approved_for_production'), bool):
            errs.append(f'ledger batch {b["batch_id"]} has an invalid kind or no recorded approved_for_production residual')
    joint = spec['weights']['joint_topic_format_bp']
    ids = set()
    for e in ledger['entries']:
        if e['entry_id'] in ids:
            errs.append(f'duplicate ledger entry {e["entry_id"]}')
        ids.add(e['entry_id'])
        f = families.get(e['family_id'])
        if e['batch_id'] not in batches:
            errs.append(f'ledger entry {e["entry_id"]} names an unknown batch')
        if f is None or e['role'] != f['role']:
            errs.append(f'ledger entry {e["entry_id"]} family unknown or role differs')
            continue
        if e['credit_state'] == 'credited_unclean' and (f['credit_state'] != 'credited' or e['role'] != 'train'):
            errs.append(f'ledger entry {e["entry_id"]} is credited but its family is not credited train')
        if e['credit_state'] == 'dev_pilot_exploratory' and (f['credit_state'] != 'dev_pilot_exploratory' or e['role'] != 'inner_dev'):
            errs.append(f'ledger entry {e["entry_id"]} dev state disagrees with its family')
        if e['credit_state'] not in ('credited_unclean', 'dev_pilot_exploratory'):
            errs.append(f'ledger entry {e["entry_id"]} has an unknown credit state')
        if e['topic'] != f['topic'] or e['format'] not in FORMATS or not joint[e['topic']][e['format']]:
            errs.append(f'ledger entry {e["entry_id"]} sits in a zero-weight or mismatched cell')
        if e['difficulty'] is not None and str(e['difficulty']) not in DIFFICULTIES:
            errs.append(f'ledger entry {e["entry_id"]} has an invalid difficulty')
        if not (isinstance(e['positions'], int) and e['positions'] > 0 and isinstance(e['rows'], int) and e['rows'] > 0):
            errs.append(f'ledger entry {e["entry_id"]} has non-positive counts')
    return errs


def deficit_matrix(spec: dict, reg: dict, ledger: dict, hashes: dict) -> dict:
    total = spec['accounting']['initial_round_total_positions']
    tgt = targets(spec)
    pp = spec['weights']['planning_parameters']
    credited = collections.Counter()
    unclassified = collections.Counter()
    dev = collections.Counter()
    credited_clusters: dict[str, set] = collections.defaultdict(set)
    dev_groups: dict[str, set] = collections.defaultdict(set)
    for e in ledger['entries']:
        key = (e['topic'], e['format'])
        if e['credit_state'] == 'credited_unclean':
            if e['difficulty'] is None:
                unclassified[key] += e['positions']
            else:
                credited[key + (str(e['difficulty']),)] += e['positions']
            credited_clusters[e['topic']].add(e['fact_cluster'])
        else:
            dev[key] += e['positions']
            dev_groups[e['topic']].add(e['source_group'])
    cells = []
    combos = []
    for t in spec['axes']['topics']:
        for f in FORMATS:
            keys = [(t, f, d) for d in DIFFICULTIES if (t, f, d) in tgt]
            if not keys:
                continue
            combo_target = sum(tgt[k] for k in keys)
            combo_credit = sum(credited[k] for k in keys) + unclassified[(t, f)]
            floor = -(-combo_target * spec['weights']['dev_floor']['pct_of_train_cell_positions'] // 100)
            combos.append({'topic': t, 'format': f, 'target_positions': combo_target, 'credited_positions': combo_credit,
                           'unclassified_difficulty_credited_positions': unclassified[(t, f)], 'deficit_positions': max(0, combo_target - combo_credit),
                           'dev_floor_positions': floor, 'dev_credited_positions': 0, 'dev_pilot_exploratory_positions': dev[(t, f)]})
            for k in keys:
                cells.append({'topic': t, 'format': f, 'difficulty': int(k[2]), 'target_positions': tgt[k], 'credited_positions': credited[k],
                              'deficit_positions': max(0, tgt[k] - credited[k])})
    fam = {f['family_id']: f for f in reg['families']}
    open_fams = {m for e in reg['overlap_edges'] if e['status'] == 'open' for m in e['a'] + e['b']}
    concept_pos: collections.Counter = collections.Counter()
    for e in ledger['entries']:
        if e['credit_state'] == 'credited_unclean' and len(fam[e['family_id']]['concept_ids']) == 1:
            concept_pos[fam[e['family_id']]['concept_ids'][0]] += e['positions']
    need = spec['min_prereq_positions']
    topics = []
    for t in spec['axes']['topics']:
        t_target = sum(c['target_positions'] for c in combos if c['topic'] == t)
        t_credit = sum(c['credited_positions'] for c in combos if c['topic'] == t)
        deficit = max(0, t_target - t_credit)
        supply = pp['supply_basis'][t]
        entry = {'topic': t, 'target_positions': t_target, 'credited_positions': t_credit, 'deficit_positions': deficit,
                 'credited_share_of_target': round(t_credit / t_target, 6), 'est_rows_needed': -(-deficit * 10000 // int(pp['positions_per_row'] * 10000)),
                 'supply_basis': supply, 'credited_fact_clusters': len(credited_clusters[t]),
                 'train_families_credited': sum(1 for f in fam.values() if f['topic'] == t and f['credit_state'] == 'credited'),
                 'train_families_candidate': sum(1 for f in fam.values() if f['topic'] == t and f['credit_state'] == 'candidate'),
                 'families_held': sum(1 for f in fam.values() if f['topic'] == t and f['credit_state'] in ('held_overlap', 'held_out_of_panel')),
                 'dev_source_groups_exploratory': len(dev_groups[t]), 'dev_source_groups_required': spec['weights']['dev_floor']['min_dev_source_groups_per_topic'],
                 'dev_source_groups_credited': 0}
        if supply == 'own_families':
            entry['min_fact_clusters_needed_at_cap'] = {str(c): -(-deficit // c) for c in pp['max_positions_per_fact_cluster_sensitivity']}
        topics.append(entry)
    ctopic = collections.Counter(c['topic'] for c in spec['concepts'])
    concepts = []
    for c in spec['concepts']:
        have = concept_pos[c['id']]
        met = all(concept_pos[r] >= need for r in c['requires'])
        status = ('satisfied' if met else 'satisfied_out_of_order') if have >= need else 'ready' if met else 'blocked'
        concepts.append({'concept': c['id'], 'topic': c['topic'], 'level': c['level'], 'equal_share_target_positions': next(x['target_positions'] for x in topics if x['topic'] == c['topic']) // ctopic[c['topic']],
                         'credited_positions': have, 'status': status, 'blocked_by': [r for r in c['requires'] if concept_pos[r] < need],
                         'creditable_families': sum(1 for f in fam.values() if c['id'] in f['concept_ids'] and f['credit_state'] in ('credited', 'candidate'))})
    credited_total = sum(c['credited_positions'] for c in combos)
    batch_flags = {b['batch_id']: b['residual_flags']['approved_for_production'] for b in ledger['batches']}
    return {
        'schema': 'tensor64-deficit-matrix-v1', 'matrix_id': 'DEFICIT_MATRIX_v1', 'spec_id': spec['spec_id'],
        'label': 'HOST / ANALYTIC / UNCLEAN. Derived from the three input files; regenerate with contract_check.py matrix --write. Not a corpus, cache or training-quality result.',
        'inputs_sha256': hashes, 'unit': spec['accounting']['unit'], 'initial_round_total_positions': total,
        'summary': {
            'credited_unclean_positions': credited_total, 'deficit_positions': total - credited_total, 'credited_share_of_initial_round': round(credited_total / total, 6),
            'shards_equivalent_credited': round(credited_total / spec['accounting']['shard_positions'], 4),
            'credited_rows': sum(e['rows'] for e in ledger['entries'] if e['credit_state'] == 'credited_unclean'),
            'credited_by_batch': {b['batch_id']: sum(e['positions'] for e in ledger['entries'] if e['batch_id'] == b['batch_id'] and e['credit_state'] == 'credited_unclean') for b in ledger['batches']},
            'credited_positions_with_approved_for_production_false': sum(e['positions'] for e in ledger['entries'] if e['credit_state'] == 'credited_unclean' and not batch_flags[e['batch_id']]),
            'strict_credit_if_production_flag_were_a_gate': sum(e['positions'] for e in ledger['entries'] if e['credit_state'] == 'credited_unclean' and batch_flags[e['batch_id']]),
            'concepts_credited_out_of_order': [c['concept'] for c in concepts if c['status'] == 'satisfied_out_of_order'],
            'dev_pilot_exploratory_positions': sum(c['dev_pilot_exploratory_positions'] for c in combos),
            'open_overlap_edges': [e['id'] for e in reg['overlap_edges'] if e['status'] == 'open'], 'families_blocked_by_open_edges': sorted(f for f in open_fams if fam[f]['role'] == 'train'),
            'unclassified_difficulty_positions': sum(unclassified.values()),
            'estimated_rows_for_full_round_at_planning_positions_per_row': -(-total * 10000 // int(pp['positions_per_row'] * 10000)),
            'scale_note': 'Source-family supply, not GPU time, bounds the round: topics[].min_fact_clusters_needed_at_cap sizes the cluster count the remaining deficit implies. SCO-309 acceptance already allows publishing a smaller valid manifest with the shortfall.'},
        'topics': topics, 'combos': combos, 'cells': cells, 'concepts': concepts}


def matrix_csv(matrix: dict) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['level', 'topic', 'format', 'difficulty', 'target_positions', 'credited_positions', 'deficit_positions', 'dev_floor_positions', 'dev_pilot_exploratory_positions', 'unclassified_difficulty_credited_positions'])
    for t in matrix['topics']:
        w.writerow(['topic', t['topic'], '', '', t['target_positions'], t['credited_positions'], t['deficit_positions'], '', '', ''])
    for c in matrix['combos']:
        w.writerow(['combo', c['topic'], c['format'], '', c['target_positions'], c['credited_positions'], c['deficit_positions'], c['dev_floor_positions'], c['dev_pilot_exploratory_positions'], c['unclassified_difficulty_credited_positions']])
    for c in matrix['cells']:
        w.writerow(['cell', c['topic'], c['format'], c['difficulty'], c['target_positions'], c['credited_positions'], c['deficit_positions'], '', '', ''])
    return out.getvalue()


def render(matrix: dict) -> str:
    return json.dumps(matrix, indent=1, ensure_ascii=False) + '\n'


def check_matrix(spec: dict, reg: dict, ledger: dict, directory: Path) -> list[str]:
    errs: list[str] = []
    total = spec['accounting']['initial_round_total_positions']
    tgt = targets(spec)
    if sum(tgt.values()) != total:
        errs.append('cell targets do not sum to the initial round total')
    ops_topic = {'retro_games_hardware': 1750000, 'science_nature_world': 1250000, 'english_short_stories': 1000000, 'grounded_conversation': 750000, 'ultra_persona': 250000}
    for t, v in ops_topic.items():
        got = sum(n for (tt, _, _), n in tgt.items() if tt == t)
        if got != v:
            errs.append(f'topic {t} target {got} differs from the coverage plan {v}')
    for f, bp in spec['weights']['format_bp'].items():
        if sum(n for (_, ff, _), n in tgt.items() if ff == f) != total * bp // 10000:
            errs.append(f'format {f} target differs from its marginal')
    hashes = {name: sha_file(directory / fn) for name, fn in FILES.items()}
    fresh = deficit_matrix(spec, reg, ledger, hashes)
    for fn, text in ((MATRIX_JSON, render(fresh)), (MATRIX_CSV, matrix_csv(fresh))):
        path = directory / fn
        if not path.exists():
            errs.append(f'{fn} missing; run matrix --write')
        elif path.read_text(encoding='utf8') != text:
            errs.append(f'{fn} is stale against its inputs; run matrix --write')
    return errs


def check_ops(spec: dict, ops_dir: Path) -> list[str]:
    errs: list[str] = []
    cur, plan = ops_dir / 'curriculum_v1.json', ops_dir / 'coverage_plan_v1.json'
    if not cur.exists() or not plan.exists():
        return ['ops curriculum files not found']
    c, p = forge.read_json(cur), forge.read_json(plan)
    if {t['id']: round(t['weight'] * 10000) for t in c['topics']} != spec['weights']['topic_bp']:
        errs.append('topic weights differ from ops curriculum_v1')
    if {k: round(v * 10000) for k, v in c['aggregate_format_mix'].items()} != spec['weights']['format_bp']:
        errs.append('format mix differs from ops curriculum_v1')
    if [(x['phase'], x['fraction_of_training'], x['prose'], x['grounded_dialogue'], x['persona_dialogue']) for x in c['format_schedule']] != \
            [(x['phase'], x['fraction_of_training'], x['prose'], x['grounded_dialogue'], x['persona_dialogue']) for x in spec['phases']]:
        errs.append('phase schedule differs from ops curriculum_v1')
    if c['cache']['initial_coverage_round_valid_target_positions'] != spec['accounting']['initial_round_total_positions'] or p['total_target_positions'] != spec['accounting']['initial_round_total_positions']:
        errs.append('initial round total differs from ops files')
    for k in ('curriculum_v1', 'coverage_plan_v1'):
        pin = spec['pins']['ops_' + k]
        if sha_file(ops_dir / (k + '.json')) != pin['sha256']:
            errs.append(f'ops {k} hash drift')
    return errs


def read_u16(path: Path) -> list[int]:
    data = array.array('H')
    data.frombytes(path.read_bytes())
    if sys.byteorder == 'big':
        data.byteswap()
    return list(data)


def audit_batch(spec: dict, reg: dict, export_dir: Path, batch_id: str, directory: Path = HERE) -> tuple[list[str], list[dict], dict]:
    """Gate a native Ultra16K export (ULTRA16K_TRAIN_EXPORT_v1) against the contract and return ledger entries."""
    errs: list[str] = []
    manifest = forge.read_json(export_dir / 'ULTRA16K_TRAIN_EXPORT_v1.json')
    pin = spec['pins']['student_tokenizer_sha256']
    for fn, meta in manifest['files'].items():
        path = export_dir / fn
        if not path.exists() or sha_file(path) != meta['sha256'] or path.stat().st_size != meta['bytes']:
            errs.append(f'export file {fn} missing or differs from its manifest hash')
    if manifest['student_tokenizer_sha256'] != pin or manifest['files']['tokenizer.json']['sha256'] != pin:
        errs.append('export tokenizer differs from the spec pin')
    if manifest['canonical_c1_spec_id'] != spec['spec_id'] or manifest['canonical_c1_spec_sha256'] != sha_file(directory / FILES['spec']):
        errs.append('export is not bound to this frozen spec file')
    known = {sha_file(directory / FILES['registry'])} | {h['sha256'] for h in reg.get('revision_history', [])}
    if manifest['source_registry_sha256'] not in known:
        errs.append('export registry hash is not a known registry revision')
    if manifest.get('teacher_logits_present') or manifest.get('teacher_scored_shard_count'):
        errs.append('a text export must not claim teacher logits or scored shards')
    tokens = read_u16(export_dir / 'train_ultra.bin')
    mask = (export_dir / 'train_ultra.assistant_mask.bin').read_bytes()
    spans = forge.read_jsonl(export_dir / 'train_ultra.doc_spans.jsonl')
    rows = forge.read_jsonl(export_dir / 'TEACHER_SCORING_INPUTS_v1.jsonl')
    if len(tokens) != len(mask) or set(mask) - {0, 1}:
        errs.append('token and mask files differ in length or the mask is not 0/1')
    eos, pad, vocab = manifest['eos_token_id'], manifest['pad_token_id'], 16384
    if any(t >= vocab or t == pad for t in tokens):
        errs.append('tokens outside the 16K vocabulary or containing PAD')
    cursor = 0
    by_id = {}
    for sp in spans:
        if sp['start'] != cursor or sp['end'] <= sp['start']:
            errs.append(f'span {sp["record_id"]} is not contiguous')
        cursor = sp['end']
        by_id[sp['record_id']] = sp
        if tokens[sp['end'] - 1] != eos or mask[sp['end'] - 1] != 1:
            errs.append(f'span {sp["record_id"]} does not end in a supervised EOS')
        segments = sp['role_segments']
        if sum(mask[sp['start']:sp['end']]) != sp['assistant_target_tokens'] or sum(g['assistant_target_tokens'] for g in segments) + 1 != sp['assistant_target_tokens'] or segments[-1]['end'] != sp['end'] - sp['start'] - 1:
            errs.append(f'span {sp["record_id"]} mask or segment sums differ from assistant_target_tokens plus the terminal EOS')
        for g in segments:
            lo, hi, body = sp['start'] + g['start'], sp['start'] + g['end'], sp['start'] + g['content_start']
            if g['role'] == 'user' and sum(mask[lo:hi]):
                errs.append(f'span {sp["record_id"]} supervises user tokens')
            if g['role'] == 'assistant' and (sum(mask[lo:body]) or sum(mask[body:hi]) != g['assistant_target_tokens']):
                errs.append(f'span {sp["record_id"]} assistant segment mask differs from its target count or supervises a role label')
            if g['role'] == 'assistant' and g['assistant_target_tokens'] > forge.LIMITS['max_answer_tokens'] + 1:
                errs.append(f'span {sp["record_id"]} assistant segment exceeds the answer token limit')
    if cursor != len(tokens) or sum(mask) != manifest['assistant_target_positions'] or len(spans) != manifest['records']:
        errs.append('span coverage, mask total or record count differs from the manifest')
    fam = {f['family_id']: f for f in reg['families']}
    src = {s['source_id']: s for s in reg['sources']}
    open_fams = {m for e in reg['overlap_edges'] if e['status'] == 'open' for m in e['a'] + e['b']}
    joint = spec['weights']['joint_topic_format_bp']
    groups: dict[tuple, list] = collections.defaultdict(lambda: [0, 0, set()])
    seen_candidates = set()
    if {r['record_id'] for r in rows} != set(by_id) or len(rows) != len(by_id):
        errs.append('scoring rows and doc_spans cover different records')
    for r in rows:
        rid = r['record_id']
        f = fam.get(r['c1_family_id'])
        if f is None:
            errs.append(f'{rid} names an unknown family')
            continue
        if r['role'] != 'train' or f['role'] != 'train' or f['credit_state'] not in ('candidate', 'credited') or f['family_id'] in open_fams:
            errs.append(f'{rid} family {f["family_id"]} is not an open-edge-free creditable train family')
        if not creditable(spec, f['rights_class']) or r['rights_status'] != f['rights_class']:
            errs.append(f'{rid} rights class is not creditable or differs from the registry')
        for sid, digest in r['source_sha256'].items():
            if sid not in src or src[sid]['family_id'] != f['family_id'] or src[sid].get('source_sha256') != digest:
                errs.append(f'{rid} source {sid} differs from the registry')
            elif src[sid].get('c1_rights_decision') in ('hold', 'drop') or not creditable(spec, src[sid]['rights_class']):
                errs.append(f'{rid} source {sid} is held, dropped or lacks creditable source rights')
        if r['topic_id'] != f['topic'] or r['format'] not in FORMATS or not joint[r['topic_id']][r['format']] or str(r['difficulty']) not in DIFFICULTIES:
            errs.append(f'{rid} sits in a zero-weight, mismatched or unclassified cell')
        if (r['persona_treatment'] == 'ultra') != (r['format'] == 'persona_dialogue'):
            errs.append(f'{rid} persona treatment disagrees with its format')
        if not r.get('review_receipt_sha256') or not r.get('reviewer_model_revision'):
            errs.append(f'{rid} has no recorded content review')
        if r['candidate_sha256'] in seen_candidates:
            errs.append(f'{rid} duplicates a candidate hash')
        seen_candidates.add(r['candidate_sha256'])
        sp = by_id.get(rid)
        if sp is None or sp['assistant_target_tokens'] != r['assistant_target_positions']:
            errs.append(f'{rid} positions differ from the native span')
            continue
        for m in r['student_visible_messages']:
            if m['role'] == 'assistant':
                for h in persona_lint(spec, m['content']):
                    if h['action'] == 'hard':
                        errs.append(f'{rid} violates persona rule {h["rule"]}')
        if str(r['difficulty']) not in DIFFICULTIES:
            continue
        g = groups[(f['family_id'], r['source_family'], r['fact_cluster'], r['topic_id'], r['format'], int(r['difficulty']))]
        g[0] += 1
        g[1] += r['assistant_target_positions']
        g[2].update(r['source_sha256'])
    entries = [{'entry_id': f'{batch_id}:{fid}:{cluster}:{fmt}:d{diff}', 'family_id': fid, 'source_id': '+'.join(sorted(ids)), 'source_group': group, 'fact_cluster': cluster,
                'role': 'train', 'credit_state': 'credited_unclean', 'topic': topic, 'format': fmt, 'difficulty': diff, 'rows': n, 'positions': pos, 'batch_id': batch_id,
                'artifact': 'train_ultra.doc_spans.jsonl'}
               for (fid, group, cluster, topic, fmt, diff), (n, pos, ids) in sorted(groups.items())]
    meta = {'batch_id': batch_id, 'kind': 'curated_export', 'native_root_private': str(export_dir), 'manifest_file': 'ULTRA16K_TRAIN_EXPORT_v1.json',
            'manifest_sha256': sha_file(export_dir / 'ULTRA16K_TRAIN_EXPORT_v1.json'), 'artifact_sha256': {fn: m['sha256'] for fn, m in manifest['files'].items()},
            'residual_flags': {'approved_for_production': all(r['accepted_for_training'] for r in rows), 'production_training_ready': bool(manifest.get('production_training_ready')),
                               'external_eval_disjointness_certified': bool(manifest.get('external_eval_disjointness_certified'))}}
    return errs, entries, meta


def apply_batch(directory: Path, export_dir: Path, batch_id: str) -> tuple[list[str], dict]:
    """Append an audited export to the ledger and mark its families credited; revisions keep the prior file hashes."""
    spec, reg, ledger = load(directory)
    if any(b['batch_id'] == batch_id for b in ledger['batches']):
        return [f'batch {batch_id} is already in the ledger'], {}
    errs, entries, meta = audit_batch(spec, reg, export_dir, batch_id, directory)
    if errs:
        return errs, {}
    for name, data in (('registry', reg), ('ledger', ledger)):
        data['revision_history'] = data.get('revision_history', []) + [{'revision': data.get('revision', 1), 'sha256': sha_file(directory / FILES[name]), 'superseded_by_batch': batch_id}]
        data['revision'] = data.get('revision', 1) + 1
    ledger['batches'].append(meta)
    ledger['entries'] += entries
    for e in entries:
        next(f for f in reg['families'] if f['family_id'] == e['family_id'])['credit_state'] = 'credited'
    for name, data in (('registry', reg), ('ledger', ledger)):
        (directory / FILES[name]).write_text(json.dumps(data, indent=1, ensure_ascii=False) + '\n', encoding='utf8')
    return [], {'batch_id': batch_id, 'entries': len(entries), 'rows': sum(e['rows'] for e in entries), 'positions': sum(e['positions'] for e in entries)}


def verify_private(spec: dict, reg: dict, ledger: dict) -> tuple[list[str], dict]:
    errs: list[str] = []
    root = Path(reg['private_root'])
    for scan in reg['scans']:
        if sha_file(root / scan['path_private']) != scan['sha256']:
            errs.append(f'scan {scan["id"]} hash differs')
    report: dict = {}
    for b in ledger['batches']:
        native = Path(b['native_root_private'])
        if not native.exists():
            errs.append(f'private native artifacts for batch {b["batch_id"]} not present on this host')
            continue
        if sha_file(native / b['manifest_file']) != b['manifest_sha256']:
            errs.append(f'batch {b["batch_id"]} manifest hash differs from the ledger')
        mine = sorted((e for e in ledger['entries'] if e['batch_id'] == b['batch_id']), key=lambda e: e['entry_id'])
        if b['kind'] == 'curated_export':
            more, entries, meta = audit_batch(spec, reg, native, b['batch_id'])
            errs += [f'batch {b["batch_id"]}: {m}' for m in more]
            if entries != mine or meta['artifact_sha256'] != b['artifact_sha256']:
                errs.append(f'batch {b["batch_id"]} ledger entries or artifact hashes differ from a fresh audit')
            continue
        for fn, digest in b['artifact_sha256'].items():
            if sha_file(native / fn) != digest:
                errs.append(f'native artifact {fn} hash differs')
        if sha_file(root / 'ASSISTANT_REVIEWED_PANEL_v1/REVIEWED_SOURCE_PANEL.json') != b['residual_flags']['reviewed_panel_manifest_sha256']:
            errs.append('reviewed panel manifest hash differs')
        seen = collections.defaultdict(lambda: [0, 0])
        for prefix in ('train', 'val'):
            spans = forge.read_jsonl(native / f'{prefix}_ultra.doc_spans.jsonl')
            for sp in spans:
                seen[sp['source_group']][0] += 1
                seen[sp['source_group']][1] += sp['assistant_target_tokens']
            if sum((native / f'{prefix}_ultra.assistant_mask.bin').read_bytes()) != sum(sp['assistant_target_tokens'] for sp in spans):
                errs.append(f'{prefix} mask sum differs from assistant_target_tokens')
        for e in mine:
            if seen[e['source_group']] != [e['rows'], e['positions']]:
                errs.append(f'ledger entry {e["entry_id"]} differs from native doc_spans {seen[e["source_group"]]}')
        lint = collections.Counter()
        for name in ('train', 'inner_dev'):
            for r in forge.read_jsonl(root / f'ASSISTANT_REVIEWED_PANEL_v1/{name}.jsonl'):
                for m in r['messages']:
                    if m['role'] == 'assistant':
                        for h in persona_lint(spec, m['content'], r.get('assistant_tokens_raw')):
                            lint[(name, h['rule'], h['action'])] += 1
        if any(k[2] == 'hard' for k in lint):
            errs.append(f'persona hard-rule hits in reviewed panel: {dict(lint)}')
        report['panel_persona_lint_hits'] = {'/'.join(k): v for k, v in lint.items()}
    report['batches_checked'] = [b['batch_id'] for b in ledger['batches']]
    return errs, report


def verify(directory: Path = HERE, ops_dir: Path | None = None, private: bool = False) -> tuple[list[str], dict]:
    spec, reg, ledger = load(directory)
    errs = check_spec(spec) + check_registry(spec, reg) + check_ledger(spec, reg, ledger) + check_matrix(spec, reg, ledger, directory)
    extra: dict = {}
    if ops_dir is not None:
        errs += check_ops(spec, ops_dir)
    if private:
        more, extra = verify_private(spec, reg, ledger)
        errs += more
    matrix = deficit_matrix(spec, reg, ledger, {n: sha_file(directory / fn) for n, fn in FILES.items()})
    return errs, {'errors': errs, 'credited_unclean_positions': matrix['summary']['credited_unclean_positions'], 'deficit_positions': matrix['summary']['deficit_positions'],
                  'open_overlap_edges': matrix['summary']['open_overlap_edges'], 'ops_checked': ops_dir is not None, 'private_checked': private, **extra}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('verify')
    p.add_argument('--private', action='store_true')
    p.add_argument('--ops-dir', type=Path)
    p = sub.add_parser('matrix')
    p.add_argument('--write', action='store_true')
    p = sub.add_parser('audit-batch')
    p.add_argument('--export-dir', type=Path, required=True)
    p.add_argument('--batch-id', required=True)
    p.add_argument('--apply', action='store_true')
    p = sub.add_parser('persona-lint')
    p.add_argument('--text', required=True)
    p.add_argument('--tokens', type=int)
    args = ap.parse_args()
    spec, reg, ledger = load()
    if args.command == 'verify':
        errs, report = verify(HERE, args.ops_dir, args.private)
        print(json.dumps(report, indent=1))
        return 1 if errs else 0
    if args.command == 'matrix':
        matrix = deficit_matrix(spec, reg, ledger, {n: sha_file(HERE / fn) for n, fn in FILES.items()})
        if args.write:
            (HERE / MATRIX_JSON).write_text(render(matrix), encoding='utf8')
            (HERE / MATRIX_CSV).write_text(matrix_csv(matrix), encoding='utf8')
        print(json.dumps(matrix['summary'], indent=1))
        return 0
    if args.command == 'audit-batch':
        if args.apply:
            errs, report = apply_batch(HERE, args.export_dir, args.batch_id)
        else:
            errs, entries, meta = audit_batch(spec, reg, args.export_dir, args.batch_id)
            report = {'entries': len(entries), 'rows': sum(e['rows'] for e in entries), 'positions': sum(e['positions'] for e in entries), 'meta': meta}
        print(json.dumps({'errors': errs, **report}, indent=1))
        return 1 if errs else 0
    hits = persona_lint(spec, args.text, args.tokens)
    print(json.dumps(hits))
    return 1 if any(h['action'] == 'hard' for h in hits) else 0


if __name__ == '__main__':
    sys.exit(main())
