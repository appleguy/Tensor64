import json
import tempfile
import unittest
from pathlib import Path
from codesign.numerics_v1.validate_cuda_qat_log import validate


class TestValidation(unittest.TestCase):
    def test_fail_closed_and_accept_complete(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'result.log'
            path.write_text('')
            with self.assertRaises(ValueError): validate(path, ['dev'], ['m'], True)
            summary = {'device':'RTX', 'dev_rows':True, 'records':[{'case':'dev', 'method':'m', 'milliseconds':0.5}]}
            events = [{'event':'pass', 'case':'dev', 'method':'m'}, {'event':'pass', 'case':'dev', 'method':'kv'}, summary]
            path.write_text('\n'.join(map(json.dumps, events)))
            self.assertEqual(validate(path, ['dev'], ['m'], True), summary)
            with self.assertRaises(ValueError): validate(path, ['dev'], ['other'], True)
            with self.assertRaises(ValueError): validate(path, ['dev'], ['m'], True, True)
            path.write_text('\n'.join(map(json.dumps, [events[0], summary])))
            with self.assertRaises(ValueError): validate(path, ['dev'], ['m'], True)


if __name__ == '__main__': unittest.main()
