import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from sco339 import j4_selection_preflight_v1 as p

class PreflightTests(unittest.TestCase):
    def test_document_and_hash_guards(self):
        rows=[{'item_key_sha256':f'{i:064x}','bytes':5187} for i in range(498)]
        rows.append({'item_key_sha256':f'{498:064x}','bytes':p.BYTES-498*5187})
        doc={'arm':'CE','panel_manifest_sha256':p.PANEL,'documents':rows}
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'scores.json'
            def save():
                b=json.dumps(doc).encode();file.write_bytes(b);return hashlib.sha256(b).hexdigest()
            h=save();self.assertEqual(len(p.read(file,h,'CE')['documents']),499)
            with self.assertRaises(ValueError):p.read(file,'0'*64,'CE')
            doc['documents'][-1]['item_key_sha256']=doc['documents'][0]['item_key_sha256']
            with self.assertRaises(ValueError):p.read(file,save(),'CE')
            doc['documents'][-1]['item_key_sha256']=f'{498:064x}'
            doc['documents'][-1]['bytes']+=1
            with self.assertRaises(ValueError):p.read(file,save(),'CE')

if __name__=='__main__':unittest.main()
