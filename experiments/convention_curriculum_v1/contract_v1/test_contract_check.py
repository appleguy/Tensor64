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
        self.assertEqual(matrix['summary']['credited_unclean_positions'], 467)
        self.assertEqual(matrix['summary']['unclassified_difficulty_positions'], 467)
        self.assertEqual(matrix['summary']['strict_credit_if_panel_flag_were_a_gate'], 0)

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
        ledger['entries'][0]['family_id'] = 'fam-n64-hardware-basics'
        self.assertTrue(any('credited' in e or 'role' in e for e in cc.check_ledger(spec, reg, ledger)))

    def test_concept_readiness_follows_credited_prerequisites(self):
        matrix = cc.deficit_matrix(SPEC, REG, LEDGER, {})
        status = {c['concept']: c for c in matrix['concepts']}
        self.assertEqual(status['water_cycle']['status'], 'satisfied')
        self.assertEqual(status['weather_clouds']['status'], 'ready')
        self.assertEqual(status['cartridges_discs']['status'], 'blocked')
        self.assertEqual(status['cartridges_discs']['blocked_by'], ['n64_hardware_basics'])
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
