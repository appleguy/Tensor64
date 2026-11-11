import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from build_eval_e0 import (
    add_source, export, inventory, persona_cards, kept_exclusions,
    candidate, build_candidates, containment_rows,
    collect_flagged_keys, dedup_candidates, assign_splits, freeze_eval_set,
)


class FactoryInventoryTest(unittest.TestCase):
    def test_verified_export_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = 'a source café'.encode()
            store = root / 'store'
            store.write_bytes(b'x' + data)
            digest = hashlib.sha256(data).hexdigest()
            sources = {}
            add_source(sources, 'doc', digest, 1, len(data), 'family')
            add_source(sources, 'doc', digest, 1, len(data), 'family')
            with self.assertRaises(ValueError):
                add_source(sources, 'doc', digest, 0, len(data), 'family')
            out = root / 'out'
            export(sources, store, out)
            self.assertEqual(json.loads(out.read_text())['text'], data.decode())
            with self.assertRaises(FileExistsError):
                export(sources, store, out)
            with self.assertRaises(ValueError):
                export({'bad': ('0' * 64, 1, len(data), 'family')}, store, root / 'bad')

    def test_persona_cards_validate_hash_and_deduplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            qa = Path(tmp)
            plan = qa / 'shard2-plan-v1'
            plan.mkdir()
            text = 'A fact written by a human.'
            unit = {'pool': 'persona', 'unit_id': 'one', 'prompt': f'fact <<<{text}>>>',
                    'source': {'doc_id': 'p1', 'source_family': 'persona',
                               'sha256': hashlib.sha256(text.encode()).hexdigest()}}
            path = plan / 'plan-s2.json'
            path.write_text(json.dumps({'units': [unit, unit]}))
            self.assertEqual(next(iter(persona_cards(qa).values()))['text'], text)
            other = json.loads(json.dumps(unit))
            other['prompt'] = 'fact <<<Another fact.>>>'
            other['source']['sha256'] = hashlib.sha256(b'Another fact.').hexdigest()
            path.write_text(json.dumps({'units': [unit, other]}))
            self.assertEqual(len(persona_cards(qa)), 2)
            unit['source']['sha256'] = '0' * 64
            path.write_text(json.dumps({'units': [unit]}))
            with self.assertRaises(ValueError):
                persona_cards(qa)

    def test_p2_roots_are_required_and_included(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p2 = {'doc_id': 'a', 'document_sha256': 'a' * 64,
                  'document_offset': 0, 'document_length': 10, 'source_family': 'f'}
            for folder in ('shard1-x/run/units/a', 'p2-luna-terra-v1/units/a'):
                d = root / folder
                d.mkdir(parents=True)
                (d / 'source.jsonl').write_text(json.dumps({'p2': p2}) + '\n')
            (root / 'shard2-plan-v1').mkdir()
            (root / 'shard2-plan-v1/plan-s2.json').write_text('{"units": []}')
            with self.assertRaises(ValueError):
                inventory(root)
            d = root / 'p2-luna-terra-clean-v1/units/b'
            d.mkdir(parents=True)
            p2['doc_id'] = 'b'
            (d / 'source.jsonl').write_text(json.dumps({'p2': p2}) + '\n')
            self.assertEqual(set(inventory(root)), {'a', 'b'})

    def test_kept_union_and_missing_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = root / 'p2-luna-terra-v1'
            source = run / 'units/u/source.jsonl'
            source.parent.mkdir(parents=True)
            source.write_text(json.dumps({'p2': {'doc_id': 'd', 'document_sha256': 'a' * 64,
                                                    'source_family': 'f'}}) + '\n')
            row = f'{run}\tu\tstyle\tpair\tdigest\n'
            for name in ('filter-v1', 'filter-v1b', 'filter-v2.partial-x'):
                p = root / name
                p.mkdir()
                (p / 'kept.tsv').write_text(row)
            result = kept_exclusions(root)
            self.assertEqual(result['unit_count'], 1)
            self.assertEqual(len(result['kept_files']), 3)
            self.assertEqual(result['documents'][0]['source_family'], 'f')
            source.unlink()
            with self.assertRaises(FileNotFoundError):
                kept_exclusions(root)

    def test_candidate_normalization_and_provenance(self):
        row = candidate('chat', '42', 'Café?', 'Déjà vu.', 'empathetic_dialogues')
        self.assertEqual(row['prompt'], 'Cafe?')
        self.assertEqual(row['raw_reference'], 'Déjà vu.')
        self.assertEqual(row['provenance'], 'human')
        self.assertEqual(candidate('story', '0', 'x', 'y', 'tinystories')['provenance'], 'synthetic-story')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'source'
            p.write_text('not the pinned bytes')
            with self.assertRaises(ValueError):
                build_candidates(p, p, p)

    def test_containment_excludes_fixed_prompt_template(self):
        q = candidate('qa', '1', 'Question: What is it?\nAnswer:', 'A thing.', 'sciq')
        rows = containment_rows(q)
        self.assertEqual(rows[0]['text'], 'What is it?')
        self.assertEqual(rows[1]['text'], 'What is it? A thing.')
        story = candidate('story', '1', 'Continue this story: One day.', 'It rained.', 'tinystories')
        self.assertEqual(containment_rows(story)[0]['text'], 'One day.')

    def test_missing_inventory_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                inventory(Path(tmp))

    def test_containment_filtering_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = candidate('qa', '1', 'Question: Stem 1?\nAnswer:', 'Ans 1.', 'sciq')
            c2 = candidate('qa', '2', 'Question: Stem 2?\nAnswer:', 'Ans 2.', 'sciq')
            c3 = candidate('chat', '3', 'Stem 1?', 'Ans 3.', 'empathetic_dialogues')
            exact_rep = root / 'exact.json'
            exact_rep.write_text(json.dumps([
                {'id': 'sciq/1#stem', 'distinct_shingles': 2, 'matched': 1, 'frac': 0.5, 'first_ref': 'ref.jsonl:1'}
            ]))
            shingle_rep = root / 'shingle.json'
            shingle_rep.write_text(json.dumps([]))
            flagged = collect_flagged_keys([exact_rep], [shingle_rep])
            self.assertIn('sciq/1', flagged)
            self.assertNotIn('sciq/2', flagged)

            # Dedup duplicate prompts
            deduped, dropped = dedup_candidates([c2, c3])
            self.assertEqual(len(deduped), 2)
            # Duplicate prompt should be dropped
            c_dup = candidate('qa', 'dup', 'Question: Stem 2?\nAnswer:', 'Ans 2b.', 'sciq')
            deduped, dropped = dedup_candidates([c2, c_dup])
            self.assertEqual(len(deduped), 1)
            self.assertEqual(dropped, ['sciq/dup'])

    def test_freeze_requires_complete_reports_and_new_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = candidate('qa', '1', 'Question: Stem 1?\nAnswer:', 'Ans 1.', 'sciq')
            candidates = root / 'candidates.jsonl'
            candidates.write_text(json.dumps(row) + '\n')
            exclusions = root / 'exclusions.json'
            exclusions.write_text('{}')
            exact = root / 'exact.json'
            shingle = root / 'shingle.json'
            shingle.write_text(json.dumps([
                {'id': row['id'] + '#stem', 'distinct_shingles': 0, 'matched': 0},
                {'id': row['id'] + '#gold', 'distinct_shingles': 0, 'matched': 0},
            ]))
            out = root / 'panel'
            with self.assertRaisesRegex(ValueError, 'missing exact containment report'):
                freeze_eval_set(candidates, [exact], [shingle], exclusions, out)
            self.assertFalse(out.exists())

            exact.write_text(json.dumps([
                {'id': row['id'] + '#stem', 'distinct_shingles': 1, 'matched': 0}
            ]))
            with self.assertRaisesRegex(ValueError, 'coverage'):
                freeze_eval_set(candidates, [exact], [shingle], exclusions, out)
            self.assertFalse(out.exists())

            out.mkdir()
            with self.assertRaises(FileExistsError):
                freeze_eval_set(candidates, [exact], [shingle], exclusions, out)

    def test_assign_splits_ratio(self):
        items = [candidate('qa', str(i), f'Question: Q{i}?\nAnswer:', f'A{i}', 'sciq') for i in range(9)]
        split_items = assign_splits(items, dev_ratio=1/3)
        dev = [x for x in split_items if x['split'] == 'dev']
        lockbox = [x for x in split_items if x['split'] == 'lockbox']
        self.assertEqual(len(dev), 3)
        self.assertEqual(len(lockbox), 6)


if __name__ == '__main__':
    unittest.main()
