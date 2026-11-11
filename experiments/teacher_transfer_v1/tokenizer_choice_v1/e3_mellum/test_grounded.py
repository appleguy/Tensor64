import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum import generate_seqkd_grounded as gen, make_grounded_chunks as chunks

class GroundedTest(unittest.TestCase):
    def test_stub_server_and_review_chunks(self):
        row = {'candidate_id':'id', 'candidate_sha256':'a'*64, 'messages':[{'role':'user','content':'What fact?'},{'role':'assistant','content':'The reviewed fact.'}]}
        prompt = gen.grounded_prompt(row)
        self.assertIn('using only the fact(s) below; do not add facts', prompt)
        self.assertIn('The reviewed fact.', prompt)
        requests = []
        class Response:
            def __init__(self, data): self.data = data
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return json.dumps(self.data).encode()
        def stub(req, timeout):
            if req.full_url.endswith('/health'): return Response({'status':'ok'})
            data = json.loads(req.data); requests.append(data)
            if req.full_url.endswith('/tokenize'): return Response({'tokens':[27,42]})
            return Response({'content':'A fact.', 'tokens':[42,28], 'stop_type':'eos', 'truncated':False})
        class Server:
            def poll(self): return None
            def terminate(self): pass
            def wait(self, timeout=None): pass
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp); kept = d/'kept'; out = d/'out'
            # Exercise the complete generator with the production membership count.
            rows = [{**row, 'candidate_id': str(i)} for i in range(2133)]
            kept.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            sha = gen.digest(kept.read_bytes())
            argv = ['gen','--kept',str(kept),'--model',str(d/'model'),'--server',str(d/'server'),'--out',str(out),'--model-sha',gen.MODEL_SHA,'--server-sha','b'*64,'--parallel','1']
            with patch.object(gen,'KEPT_SHA',sha), patch('sys.argv',argv), patch.object(gen,'urlopen',side_effect=stub), patch.object(gen.subprocess,'Popen',return_value=Server()): gen.main()
            self.assertEqual(requests[1]['n_predict'],160)
            answers = [json.loads(x) for x in (out/'generated.jsonl').read_text().splitlines()]
            self.assertEqual(len(answers),2133)
            self.assertEqual(answers[0]['status'],'pending_review')
            self.assertEqual(gen.classify({**answers[0], 'stop_type':'limit'}),'truncated_or_non_native_stop')
            with patch.object(chunks,'KEPT_SHA',sha):
                self.assertEqual(chunks.make_chunks(kept,out/'generated.jsonl',out/'manifest.json',d/'chunks',100),(2133,22))
                sample=json.loads((d/'chunks/grounded-001.json').read_text())
                self.assertEqual(sample[0]['reviewed_reference'],'The reviewed fact.')
                with self.assertRaises(FileExistsError): chunks.make_chunks(kept,out/'generated.jsonl',out/'manifest.json',d/'chunks',100)
        row['messages'][-1]['content']='<|im_end|>'
        with self.assertRaises(ValueError): gen.grounded_prompt(row)

class ReviewBindingTest(unittest.TestCase):
    def test_reference_conditioned_binding_and_rejected_rows(self):
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.review_seqkd import accepted, answer_sha
        row={'candidate_id':'a','candidate_sha256':'a'*64,'messages':[{'role':'user','content':'Question?'},{'role':'assistant','content':'Reference.'}]}
        item={'candidate_id':'a','candidate_sha256':'a'*64,'context_sha256':gen.digest(gen.grounded_prompt(row).encode()),'answer':'Answer.','tokens':[42,28],'stop_type':'eos','truncated':False,'status':'pending_review'}
        review={'candidate_id':'a','candidate_sha256':'a'*64,'answer_sha256':answer_sha('Answer.'),'reviewer':'reviewer','grounded':True,'safe':True}
        self.assertEqual(len(accepted([row],[item],[review],gen.grounded_prompt)),1)
        with self.assertRaises(ValueError): accepted([row],[item],[review])
        with self.assertRaises(ValueError): accepted([row],[item],[{**review,'grounded':False}],gen.grounded_prompt)
        with self.assertRaises(ValueError): accepted([row],[item],[{**review,'answer_sha256':'0'*64}],gen.grounded_prompt)
