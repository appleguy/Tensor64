import copy
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contract_check as cc

SPEC, REG, LEDGER = cc.load()


def fresh():
    return copy.deepcopy(SPEC), copy.deepcopy(REG), copy.deepcopy(LEDGER)


class ContractTests(unittest.TestCase):
    def test_committed_contract_verifies(self):
        errs, report = cc.verify()
        self.assertEqual(errs, [])
        self.assertEqual(report['credited_unclean_positions'] + report['deficit_positions'], 5000000)

    def test_targets_match_owner_marginals(self):
        t = cc.targets(SPEC)
        self.assertEqual(len(t), 33)
        self.assertEqual(sum(t.values()), 5000000)
        topic = {k: sum(v for (a, _, _), v in t.items() if a == k) for k in SPEC['axes']['topics']}
        self.assertEqual(topic, {'retro_games_hardware': 1750000, 'science_nature_world': 1250000, 'english_short_stories': 1000000, 'grounded_conversation': 750000, 'ultra_persona': 250000})
        fmt = {k: sum(v for (_, a, _), v in t.items() if a == k) for k in cc.FORMATS}
        self.assertEqual(fmt, {'prose': 2250000, 'grounded_dialogue': 2250000, 'persona_dialogue': 500000})

    def test_allocation_preserves_total_for_odd_sizes(self):
        for total in (1, 7, 999983, 1234567):
            self.assertEqual(sum(cc.targets(SPEC, total).values()), total)

    def test_committed_matrix_is_current_and_idempotent(self):
        hashes = {n: cc.sha_file(cc.HERE / fn) for n, fn in cc.FILES.items()}
        matrix = cc.deficit_matrix(SPEC, REG, LEDGER, hashes)
        self.assertEqual(cc.render(matrix), (cc.HERE / cc.MATRIX_JSON).read_text(encoding='utf8'))
        self.assertEqual(cc.matrix_csv(matrix), (cc.HERE / cc.MATRIX_CSV).read_text(encoding='utf8'))
        self.assertEqual(matrix['summary']['credited_unclean_positions'], 1200)
        self.assertEqual(matrix['summary']['credited_by_batch'], {'C1-scoped-pilot': 467, 'C2-curated-20261101': 733})
        self.assertEqual(matrix['summary']['unclassified_difficulty_positions'], 467)
        self.assertEqual(matrix['summary']['strict_credit_if_production_flag_were_a_gate'], 0)
        self.assertEqual(matrix['summary']['concepts_credited_out_of_order'], ['n64_controller_generations'])

    def test_stale_matrix_is_detected(self):
        spec, reg, ledger = fresh()
        ledger['entries'][0]['positions'] += 1
        self.assertTrue(any('stale' in e for e in cc.check_matrix(spec, reg, ledger, cc.HERE)))

    def test_undeclared_macro_family_role_span_fails(self):
        spec, reg, _ = fresh()
        reg['overlap_edges'] = [e for e in reg['overlap_edges'] if e['id'] != 'OV-001']
        errs = cc.check_registry(spec, reg)
        self.assertTrue(any('space_astronomy' in e and 'without a declared' in e for e in errs))

    def test_credit_inside_open_edge_fails(self):
        spec, reg, _ = fresh()
        next(f for f in reg['families'] if f['family_id'] == 'fam-moon-phases')['credit_state'] = 'credited'
        self.assertTrue(any('fam-moon-phases' in e and 'credited' in e for e in cc.check_registry(spec, reg)))

    def test_unlabelled_hold_fails(self):
        spec, reg, _ = fresh()
        next(f for f in reg['families'] if f['family_id'] == 'fam-tides')['credit_state'] = 'held_overlap'
        self.assertTrue(any('held_overlap without an open edge' in e for e in cc.check_registry(spec, reg)))

    def test_edge_cross_role_flag_must_match_roles(self):
        spec, reg, _ = fresh()
        next(e for e in reg['overlap_edges'] if e['id'] == 'OV-003')['cross_role'] = True
        self.assertTrue(any('OV-003' in e for e in cc.check_registry(spec, reg)))

    def test_family_source_role_mismatch_and_eval_source_fail(self):
        spec, reg, _ = fresh()
        reg['sources'][0]['role'] = 'selection'
        errs = cc.check_registry(spec, reg)
        self.assertTrue(any('role differs' in e for e in errs))
        self.assertTrue(any('evaluation or fixture' in e for e in errs))

    def test_eval_asset_must_stay_forbidden(self):
        spec, reg, _ = fresh()
        reg['eval_assets'][0]['training_admission'] = 'ALLOWED'
        self.assertTrue(any('FORBIDDEN' in e for e in cc.check_registry(spec, reg)))

    def test_concept_cycle_and_level_violation_fail(self):
        spec, _, _ = fresh()
        byid = {c['id']: c for c in spec['concepts']}
        byid['n64_hardware_basics']['requires'] = ['cartridges_discs']
        self.assertTrue(any('cycle' in e for e in cc.check_concepts(spec, cc.REPO)))
        spec, _, _ = fresh()
        next(c for c in spec['concepts'] if c['id'] == 'stars')['level'] = 1
        self.assertTrue(any('below prerequisite' in e for e in cc.check_concepts(spec, cc.REPO)))

    def test_weight_marginal_mismatch_fails(self):
        spec, _, _ = fresh()
        spec['weights']['joint_topic_format_bp']['retro_games_hardware']['prose'] += 100
        errs = cc.check_spec(spec)
        self.assertTrue(any('joint row' in e for e in errs) and any('joint column' in e for e in errs))

    def test_question_families_must_cover_every_difficulty(self):
        spec, _, _ = fresh()
        for q in spec['axes']['question_families']:
            q['difficulty'] = min(q['difficulty'], 2)
        self.assertTrue(any('question_families' in e for e in cc.check_spec(spec)))

    def test_persona_pin_drift_fails(self):
        spec, _, _ = fresh()
        spec['pins']['persona_contract']['sha256'] = '0' * 64
        self.assertTrue(any('persona_contract' in e for e in cc.check_spec(spec)))

    def test_ledger_rejects_zero_weight_cell_and_family_mismatch(self):
        spec, reg, ledger = fresh()
        ledger['entries'][0]['format'] = 'prose'
        ledger['entries'][0]['topic'] = 'grounded_conversation'
        errs = cc.check_ledger(spec, reg, ledger)
        self.assertTrue(any('zero-weight or mismatched' in e for e in errs))

    def test_ledger_credit_requires_credited_family(self):
        spec, reg, ledger = fresh()
        ledger['entries'][0]['family_id'] = 'fam-moon-phases'
        self.assertTrue(any('credited' in e or 'role' in e for e in cc.check_ledger(spec, reg, ledger)))

    def test_concept_readiness_follows_credited_prerequisites(self):
        matrix = cc.deficit_matrix(SPEC, REG, LEDGER, {})
        status = {c['concept']: c for c in matrix['concepts']}
        self.assertEqual(status['water_cycle']['status'], 'satisfied')
        self.assertEqual(status['weather_clouds']['status'], 'ready')
        self.assertEqual(status['cartridges_discs']['status'], 'ready')
        self.assertEqual(status['save_progress']['status'], 'blocked')
        self.assertEqual(status['save_progress']['blocked_by'], ['cartridges_discs', 'memory_storage'])
        self.assertEqual(status['n64_controller_generations']['status'], 'satisfied_out_of_order')
        self.assertEqual(status['groundwater']['creditable_families'], 0)

    def test_persona_examples_pass_and_violations_are_caught(self):
        text = (cc.KIT / 'PERSONA.md').read_text(encoding='utf8')
        answers = re.findall(r'^Ultra: (.+)$', text, re.M)
        self.assertGreaterEqual(len(answers), 4)
        for a in answers:
            self.assertEqual([h for h in cc.persona_lint(SPEC, a) if h['action'] == 'hard'], [], a)
        cases = {'PR01': 'As an AI, I cannot say.', 'PR02': '**Bold** answer.', 'PR04': 'I live inside the cartridge.', 'PR05': 'I can see you smiling.',
                 'PR06': 'Welcome back, friend.', 'PR07': 'Sure thing, darling.', 'PR08': "I'm 12 years old.", 'PR03': 'Answer <think>hmm</think>', 'PR10': 'Want to flirt?'}
        for rule, sample in cases.items():
            self.assertIn(rule, [h['rule'] for h in cc.persona_lint(SPEC, sample)], sample)
        self.assertEqual(cc.persona_lint(SPEC, "I'm the console herself, not someone living in a cartridge."), [])
        self.assertIn('PR09', [h['rule'] for h in cc.persona_lint(SPEC, 'ok', token_count=97)])
        self.assertEqual(cc.persona_lint(SPEC, 'ok', token_count=96), [])


if __name__ == '__main__':
    unittest.main()


import hashlib
import json
import shutil
import tempfile

PRIVATE_BATCH = Path('/Volumes/NVM/Tensor64-Private/working/convention_curriculum_v1_20261101/ULTRA16K_TRAIN_EXPORT_v1_C1_FINAL_20261101')
sha = lambda b: hashlib.sha256(b).hexdigest()


def build_export(directory: Path, spec_sha: str, registry_sha: str, tokenizer: bytes = b'tokenizer-bytes', mutate=None) -> Path:
    """Write a two-record synthetic Ultra16K export that satisfies the batch audit."""
    out = Path(tempfile.mkdtemp(dir=directory))
    toks, mask, spans, rows = [], [], [], []
    specs = [('rec-a', 'fam-tides', 'science_nature_world', 'grounded_dialogue', 1, 'noaa-ocean-tides', 'tides-and-tidal-range', 'ocean-tides', 'RC1_us_federal_work', 'plain'),
             ('rec-b', 'fam-ultra-persona-policy', 'ultra_persona', 'persona_dialogue', 2, 'tensor64-ultra-owner-policy', 'ultra-identity-current-demo', 'ultra-identity', 'RC3_owner_original', 'ultra')]
    src = {s['source_id']: s for s in REG['sources']}
    for i, (rid, fam, topic, fmt, diff, group, cluster, sid, rc, treat) in enumerate(specs):
        start = len(toks)
        toks += [10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 0]
        mask += [0] * 6 + [1] * 4 + [1]
        spans.append({'record_id': rid, 'start': start, 'end': start + 11, 'assistant_target_tokens': 5, 'source_group': group, 'fact_cluster': cluster, 'eos_token_id': 0,
                      'role_segments': [{'role': 'user', 'start': 0, 'content_start': 1, 'end': 5, 'assistant_target_tokens': 0}, {'role': 'assistant', 'start': 5, 'content_start': 6, 'end': 10, 'assistant_target_tokens': 4}]})
        rows.append({'record_id': rid, 'c1_family_id': fam, 'role': 'train', 'rights_status': rc, 'source_sha256': {sid: src[sid]['source_sha256']}, 'topic_id': topic, 'format': fmt, 'difficulty': diff,
                     'persona_treatment': treat, 'review_receipt_sha256': 'r' * 64, 'reviewer_model_revision': 'critic', 'candidate_sha256': f'{i}' * 64, 'assistant_target_positions': 5,
                     'student_visible_messages': [{'role': 'user', 'content': 'Why do tides happen?'}, {'role': 'assistant', 'content': 'Mostly the Moon pulls on the ocean.'}],
                     'source_family': group, 'fact_cluster': cluster, 'accepted_for_training': False})
    state = {'toks': toks, 'mask': mask, 'spans': spans, 'rows': rows, 'tokenizer': tokenizer,
             'manifest': {'student_tokenizer_sha256': sha(tokenizer), 'canonical_c1_spec_id': 'CURRICULUM_SPEC_v1', 'canonical_c1_spec_sha256': spec_sha, 'source_registry_sha256': registry_sha,
                          'eos_token_id': 0, 'pad_token_id': 1, 'assistant_target_positions': 10, 'records': 2, 'teacher_logits_present': False, 'production_training_ready': False}}
    if mutate:
        mutate(state)
    (out / 'train_ultra.bin').write_bytes(b''.join(t.to_bytes(2, 'little') for t in state['toks']))
    (out / 'train_ultra.assistant_mask.bin').write_bytes(bytes(state['mask']))
    (out / 'train_ultra.doc_spans.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in state['spans']), encoding='utf8')
    (out / 'TEACHER_SCORING_INPUTS_v1.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in state['rows']), encoding='utf8')
    (out / 'tokenizer.json').write_bytes(state['tokenizer'])
    files = {fn: {'sha256': sha((out / fn).read_bytes()), 'bytes': (out / fn).stat().st_size} for fn in ('train_ultra.bin', 'train_ultra.assistant_mask.bin', 'train_ultra.doc_spans.jsonl', 'TEACHER_SCORING_INPUTS_v1.jsonl', 'tokenizer.json')}
    (out / 'ULTRA16K_TRAIN_EXPORT_v1.json').write_text(json.dumps(dict(state['manifest'], files=files)), encoding='utf8')
    return out


class BatchAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.dir = self.tmp / 'contract'
        shutil.copytree(cc.HERE, self.dir, ignore=shutil.ignore_patterns('__pycache__'))
        self.token = sha(b'tokenizer-bytes')
        spec = json.loads((self.dir / cc.FILES['spec']).read_text(encoding='utf8'))
        spec['pins']['student_tokenizer_sha256'] = self.token
        (self.dir / cc.FILES['spec']).write_text(json.dumps(spec, indent=1) + '\n', encoding='utf8')
        ledger = json.loads((self.dir / cc.FILES['ledger']).read_text(encoding='utf8'))
        ledger['tokenizer_sha256'] = self.token
        (self.dir / cc.FILES['ledger']).write_text(json.dumps(ledger, indent=1) + '\n', encoding='utf8')
        self.spec, self.reg, self.ledger = cc.load(self.dir)

    def export(self, mutate=None):
        return build_export(self.tmp, cc.sha_file(self.dir / cc.FILES['spec']), cc.sha_file(self.dir / cc.FILES['registry']), mutate=mutate)

    def audit(self, mutate=None, reg=None):
        errs, entries, meta = cc.audit_batch(self.spec, reg or self.reg, self.export(mutate), 'T1', self.dir)
        return errs, entries

    def test_clean_batch_yields_cell_entries(self):
        errs, entries = self.audit()
        self.assertEqual(errs, [])
        self.assertEqual([(e['topic'], e['format'], e['difficulty'], e['positions']) for e in entries], [('science_nature_world', 'grounded_dialogue', 1, 5), ('ultra_persona', 'persona_dialogue', 2, 5)])

    def assertRejects(self, mutate, needle, reg=None):
        errs, _ = self.audit(mutate, reg)
        self.assertTrue(any(needle in e for e in errs), errs)

    def test_user_token_supervision_is_rejected(self):
        self.assertRejects(lambda s: s['mask'].__setitem__(2, 1), 'supervises user tokens')

    def test_role_label_supervision_is_rejected(self):
        self.assertRejects(lambda s: s['mask'].__setitem__(5, 1), 'role label')

    def test_missing_terminal_eos_is_rejected(self):
        self.assertRejects(lambda s: s['mask'].__setitem__(10, 0), 'EOS')

    def test_pad_token_is_rejected(self):
        self.assertRejects(lambda s: s['toks'].__setitem__(3, 1), 'PAD')

    def test_noncontiguous_span_is_rejected(self):
        self.assertRejects(lambda s: s['spans'][1].__setitem__('start', 12), 'contiguous')

    def test_zero_weight_cell_is_rejected(self):
        self.assertRejects(lambda s: s['rows'][0].update(topic_id='grounded_conversation'), 'zero-weight')
        self.assertRejects(lambda s: s['rows'][0].update(topic_id='ultra_persona', format='grounded_dialogue'), 'zero-weight')

    def test_unclassified_difficulty_is_rejected(self):
        self.assertRejects(lambda s: s['rows'][0].update(difficulty=None), 'unclassified')

    def test_persona_treatment_must_match_format(self):
        self.assertRejects(lambda s: s['rows'][0].update(persona_treatment='ultra'), 'persona treatment')

    def test_wrong_rights_class_is_rejected(self):
        self.assertRejects(lambda s: s['rows'][0].update(rights_status='RC4_open_license_attribution'), 'rights')

    def test_source_hash_mismatch_is_rejected(self):
        self.assertRejects(lambda s: s['rows'][0].update(source_sha256={'ocean-tides': '0' * 64}), 'differs from the registry')

    def test_source_hold_cannot_inherit_a_cleared_family(self):
        for decision in ('hold', 'drop'):
            with self.subTest(decision=decision):
                reg = copy.deepcopy(self.reg)
                source = next(s for s in reg['sources'] if s['source_id'] == 'ocean-tides')
                source['c1_rights_decision'] = decision
                self.assertRejects(None, 'lacks creditable source rights', reg)

    def test_persona_hard_rule_in_answer_is_rejected(self):
        def mutate(s):
            s['rows'][0]['student_visible_messages'][1]['content'] = 'As an AI, I cannot say.'
        self.assertRejects(mutate, 'persona rule PR01')

    def test_duplicate_candidate_is_rejected(self):
        self.assertRejects(lambda s: s['rows'][1].update(candidate_sha256=s['rows'][0]['candidate_sha256']), 'duplicates')

    def test_held_or_open_edge_family_is_rejected(self):
        self.assertRejects(lambda s: s['rows'][0].update(c1_family_id='fam-moon-phases', topic_id='science_nature_world'), 'open-edge-free')

    def test_teacher_logit_claim_and_stale_spec_binding_are_rejected(self):
        self.assertRejects(lambda s: s['manifest'].update(teacher_logits_present=True), 'teacher logits')
        self.assertRejects(lambda s: s['manifest'].update(canonical_c1_spec_sha256='0' * 64), 'frozen spec')
        self.assertRejects(lambda s: s['manifest'].update(source_registry_sha256='0' * 64), 'registry revision')

    def test_wrong_tokenizer_is_rejected(self):
        self.assertRejects(lambda s: s.update(tokenizer=b'other'), 'tokenizer')

    def test_apply_credits_families_records_revisions_and_blocks_replay(self):
        before = cc.sha_file(self.dir / cc.FILES['ledger'])
        revision = self.ledger.get('revision', 1)
        export = self.export()
        errs, report = cc.apply_batch(self.dir, export, 'T1')
        self.assertEqual(errs, [])
        self.assertEqual(report['positions'], 10)
        spec, reg, ledger = cc.load(self.dir)
        self.assertEqual(ledger['revision'], revision + 1)
        self.assertEqual(ledger['revision_history'][-1]['sha256'], before)
        self.assertEqual(cc.check_registry(spec, reg), [])
        self.assertEqual(cc.check_ledger(spec, reg, ledger), [])
        self.assertEqual(sum(e['positions'] for e in ledger['entries'] if e['batch_id'] == 'T1'), 10)
        again, _ = cc.apply_batch(self.dir, export, 'T1')
        self.assertTrue(any('already in the ledger' in e for e in again))

    @unittest.skipUnless(PRIVATE_BATCH.exists(), 'private C2 export not on this host')
    def test_real_c2_batch_matches_the_ledger(self):
        errs, entries, meta = cc.audit_batch(SPEC, REG, PRIVATE_BATCH, 'C2-curated-20261101')
        self.assertEqual(errs, [])
        self.assertEqual(entries, sorted((e for e in LEDGER['entries'] if e['batch_id'] == 'C2-curated-20261101'), key=lambda e: e['entry_id']))
        self.assertEqual(sum(e['positions'] for e in entries), 733)
