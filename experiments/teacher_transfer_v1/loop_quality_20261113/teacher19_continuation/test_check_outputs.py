import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import check_outputs as c

REPO = Path(__file__).resolve().parents[4]
PANEL = REPO / 'experiments/g2b_sft_design/sft_panel.py'
QUESTIONS = REPO / 'experiments/g2b_sft_design/loop_eval_questions.jsonl'


class OutputsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        export = self.root / 'export'
        export.mkdir()
        files = {}
        for name in c.EXPORT_FILES:
            content = name.encode()
            (export / name).write_bytes(content)
            files[name] = {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
        self.manifest = {'schema': 't64-g3-export-v1', 'checkpoint_sha256': c.FINALS['sqqwen'],
                         'architecture_sha256': c.ARCH_SHA, 'tokenizer_sha256': c.TOKENIZER_SHA,
                         'context': 256, 'files': files}
        self.write_manifest()
        general, extra = c.panel_inputs(PANEL, QUESTIONS)
        standard = [('heldout', 'synthetic heldout %d' % i) for i in range(40)]
        standard += [('general', q) for q in general]
        standard += [('history', 'synthetic heldout %d' % i) for i in range(8)]
        self.panels = {'panel-t75': self.rows(standard), 'panel-greedy': self.rows(standard),
                       'loop400': self.rows(extra)}
        for name in self.panels:
            (self.root / name).mkdir()
            self.write_panel(name)

    @staticmethod
    def rows(items):
        return [dict(kind=kind, prompt=q, gen='synthetic fixture answer', n_tokens=10,
                     prompt_tokens=20, stop='eos', max_4gram=0, distinct2=0.75,
                     f1=0.5 if kind in ('heldout', 'history') else None) for kind, q in items]

    def write_manifest(self):
        (self.root / 'export/manifest.json').write_text(json.dumps(self.manifest))

    def write_panel(self, name):
        rows = self.panels[name]
        groups = {kind: [r for r in rows if r['kind'] == kind] for kind in {r['kind'] for r in rows}}
        groups['all'] = rows
        summary = {kind: dict(n=len(rs), eos_rate=1.0, window_rate=0.0, mean_tokens=10.0,
                             loop_rate=0.0, mean_distinct2=0.75,
                             mean_f1=0.5 if any(r['f1'] is not None for r in rs) else 0.0)
                   for kind, rs in groups.items()}
        summary.update(sampler='t75' if name == 'panel-t75' else 'greedy',
                       int_attention_max_abs=0.0, int_attention_int32_headroom_x=2147483648.0)
        (self.root / name / 'summary.json').write_text(json.dumps(summary))
        (self.root / name / 'generations.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def check(self, arm='sqqwen', **inputs):
        return c.check(self.root, arm, **dict(panel_source=PANEL, loop_questions=QUESTIONS, **inputs))

    def test_complete_structural_result_contains_only_file_identities(self):
        result = self.check()
        self.assertFalse(result['authorization'])
        self.assertFalse(result['quality_equivalence'])
        self.assertFalse(result['panel_execution_authenticated'])
        self.assertEqual(result['loop_questions_sha256'], c.QUESTIONS_SHA)
        self.assertEqual(len(result['files']), len(c.EXPORT_FILES) + 7)
        self.assertNotIn('synthetic fixture answer', json.dumps(result))

    def test_wrong_arm_and_export_corruption_reject(self):
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.check('sqnemo')
        (self.root / 'export/g3_rows.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'file mismatch'):
            self.check()

    def test_empty_json_objects_are_not_a_completed_loop(self):
        (self.root / 'loop400/generations.jsonl').write_text('{}\n' * 400)
        with self.assertRaisesRegex(ValueError, 'invalid generation'):
            self.check()

    def test_missing_loop_row_fails_even_with_consistent_summary(self):
        self.panels['loop400'].pop()
        self.write_panel('loop400')
        with self.assertRaisesRegex(ValueError, 'question identity or order'):
            self.check()

    def test_same_count_reordered_or_replaced_questions_reject(self):
        rows = self.panels['loop400']
        rows[0], rows[1] = rows[1], rows[0]
        self.write_panel('loop400')
        with self.assertRaisesRegex(ValueError, 'question identity or order'):
            self.check()
        rows[0], rows[1] = rows[1], rows[0]
        rows[0]['prompt'] = 'unrelated question'
        self.write_panel('loop400')
        with self.assertRaisesRegex(ValueError, 'question identity or order'):
            self.check()

    def test_standard_panel_truncation_and_sampler_prompt_drift_reject(self):
        rows = self.panels['panel-greedy']
        rows[0]['prompt'] = rows[-8]['prompt'] = 'different synthetic heldout'
        self.write_panel('panel-greedy')
        with self.assertRaisesRegex(ValueError, 'paired panel prompt'):
            self.check()
        rows[0]['prompt'] = rows[-8]['prompt'] = 'synthetic heldout 0'
        rows.pop()
        self.write_panel('panel-greedy')
        with self.assertRaisesRegex(ValueError, 'standard panel prompt'):
            self.check()

    def test_summary_cannot_claim_unobserved_success_or_loops(self):
        p = self.root / 'loop400/summary.json'
        summary = json.loads(p.read_text())
        summary['all']['loop_rate'] = 0.5
        p.write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, 'aggregate mismatch'):
            self.check()

    def test_eot_is_valid_and_not_counted_as_eos(self):
        name = 'loop400'
        for r in self.panels[name]:
            r['stop'] = 'eot'
        self.write_panel(name)
        p = self.root / name / 'summary.json'
        summary = json.loads(p.read_text())
        for kind in ('all', 'evalq', 'trainq'):
            summary[kind]['eos_rate'] = 0.0
        p.write_text(json.dumps(summary))
        self.check()

    def test_nonfinite_boolean_and_impossible_token_fields_reject(self):
        row = self.panels['loop400'][0]
        for field, value in [('distinct2', float('nan')), ('n_tokens', True),
                             ('n_tokens', 237), ('f1', -0.1), ('stop', 'unknown')]:
            old = row[field]
            row[field] = value
            self.write_panel('loop400')
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.check()
            row[field] = old

    def test_pinned_inputs_and_output_links_reject(self):
        changed = self.root / 'changed-questions.jsonl'
        changed.write_bytes(QUESTIONS.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'question identity'):
            c.check(self.root, 'sqqwen', panel_source=PANEL, loop_questions=changed)
        (self.root / 'link').symlink_to(self.root / 'export/g3_rows.bin')
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            self.check()

    def test_cli_checks_real_files_without_reporting_answers(self):
        cmd = [sys.executable, '-B', str(Path(c.__file__).resolve()), str(self.root),
               'sqqwen', '--panel-source', str(PANEL), '--loop-questions', str(QUESTIONS)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(json.loads(result.stdout)['panel_execution_authenticated'])
        self.assertNotIn('synthetic fixture answer', result.stdout)
        (self.root / 'loop400/generations.jsonl').write_text('{}\n' * 400)
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')


if __name__ == '__main__':
    unittest.main()
