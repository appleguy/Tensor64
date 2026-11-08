import copy
import unittest
from unittest.mock import patch
from experiments.convention_curriculum_v1.compile_p2_qa_v1 import compile_unit, sha, TOKENIZER, PairQuestionMismatch
from experiments.g2b_sft_design.templates import load_tokenizer, EOS, IGNORE


class PairedCompileTest(unittest.TestCase):
    def test_pairs_masks_and_unadmitted(self):
        source = {'p2': {'doc_id': 'doc', 'source_family': 'f'}, 'source_id': 'doc',
                  'role': 'train', 'fixture_only': False, 'approved_for_training': True,
                  'text': 'ground', 'source_sha256': sha(b'ground'), 'fact_cluster': 'fact'}
        unit = {'source': source}
        base = {'role': 'train', 'source_ids': ['doc'], 'source_shas': {'doc': sha(b'ground')},
                'messages': [{'role': 'user', 'content': 'Why?'}, {'role': 'assistant', 'content': 'Because.'}],
                'candidate_sha256': 'a'}
        n = {**base, 'candidate_id': 'n', 'style': 'plain'}
        u = {**copy.deepcopy(base), 'candidate_id': 'u', 'style': 'ultra', 'parent_candidate_id': 'n'}
        packet = {'sources': [source], 'role': 'train', 'system_prompt_for_student': 'Be Ultra.'}
        bundles = [{'drafts': {'packet': packet, 'candidates': [c]}, 'reviews': [], 'reviewer': 'critic'} for c in [n, u]]
        with patch('experiments.convention_curriculum_v1.compile_p2_qa_v1.forge.accept_reviews'), patch('experiments.convention_curriculum_v1.compile_p2_qa_v1.forge.validate_export_bundles', return_value=[(n, 'c'), (u, 'c')]):
            rows = compile_unit(unit, bundles, [], load_tokenizer(TOKENIZER))
            self.assertEqual([r['voice'] for r in rows], ['neutral', 'ultra'])
            self.assertTrue(all(r['labels'][-1] == EOS and IGNORE in r['labels'] and not r['accepted_for_training'] for r in rows))
            u['messages'][0]['content'] = 'Changed?'
            with self.assertRaises(PairQuestionMismatch): compile_unit(unit, bundles, [], load_tokenizer(TOKENIZER))

if __name__ == '__main__': unittest.main()

class ContextTest(unittest.TestCase):
    def test_context_requires_every_receipt_and_legacy_is_conservative(self):
        import json, tempfile
        from pathlib import Path
        from experiments.convention_curriculum_v1.compile_p2_qa_v1 import unit_call_context
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipts = []
            for index, context in enumerate(('none', 'guidance')):
                call = root / 'units' / 'u' / 'neutral' / 'calls' / str(index)
                (call / 'nar-receipt').mkdir(parents=True)
                receipt = {'model': 'codex/m', 'isolation': {'working_directory': '/tmp/x'}, 'prompt_sha256': sha(b'p')}
                receipts.append(receipt)
                (call / 'receipt.json').write_text(json.dumps(receipt))
                (call / 'nar-receipt' / 'receipt.jsonl').write_text(json.dumps({'phase': 'manifest', 'injectedContext': context, 'sandbox': 'read-only', 'webSearch': 'disabled', 'model': 'm', 'workspace': '/tmp/x', 'prompt': 'p', 'providerBoundCapture': 'unverified'}) + '\n')
            self.assertEqual(unit_call_context(root, 'u', receipts), 'owner-rules-injected')
            with self.assertRaises(ValueError): unit_call_context(root, 'u', receipts[:1])
