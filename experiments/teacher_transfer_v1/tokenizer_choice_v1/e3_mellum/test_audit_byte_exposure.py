import copy
import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.audit_byte_exposure import audit


class ExposureTest(unittest.TestCase):
    def test_locked_dose_and_paired_sequence(self):
        rows = [{'step': i, 'e3v2': {'bytes': 100, 'total_bytes': 100*i,
                'update_document_sha256': str(i)*64, 'document_stream_sha256': str(i+2)*64}}
                for i in (1, 2)]
        self.assertEqual(audit(rows, copy.deepcopy(rows), 2, 200), 200)
        altered = copy.deepcopy(rows)
        altered[1]['e3v2']['update_document_sha256'] = 'a'*64
        with self.assertRaisesRegex(ValueError, 'paired exposure'):
            audit(rows, altered, 2, 200)
        with self.assertRaisesRegex(ValueError, 'dose'):
            audit(rows, rows, 2, 205)
        with self.assertRaisesRegex(ValueError, 'missing'):
            audit(rows[:1], rows, 2, 200)


if __name__ == '__main__':
    unittest.main()
