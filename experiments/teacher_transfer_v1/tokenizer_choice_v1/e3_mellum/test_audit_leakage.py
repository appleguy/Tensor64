import sqlite3
import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.audit_leakage import Auditor


class AuditTest(unittest.TestCase):
    def test_normalization_shingles_transitive_clusters_and_fragments(self):
        encode = lambda text: [int(x) for x in text.split()] if text[0].isdigit() else []
        with sqlite3.connect(':memory:') as db:
            audit = Auditor(db, encode, [('answer:0:answer', 'Secret Answer')])
            audit.add('panel', 'HELLO  World')
            audit.add('train:a', 'hello world')
            audit.add('train:b', ' '.join(map(str, range(65))))
            audit.add('train:c', ' '.join(map(str, range(1, 66))))
            audit.add('sft', 'A secret answer appears')
            report = audit.report()
        self.assertEqual(sorted(len(x) for x in report['duplicate_clusters']), [2, 2])
        self.assertEqual(report['protected_fragment_matches'][0]['source'], 'sft')
        self.assertEqual(report['documents'], 5)


if __name__ == '__main__':
    unittest.main()
