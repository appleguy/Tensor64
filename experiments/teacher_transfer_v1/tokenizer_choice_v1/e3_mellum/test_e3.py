import hashlib
import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.generate_seqkd import prompt_for, classify
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.review_seqkd import accepted, answer_sha
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.build_replay import records

class TestE3(unittest.TestCase):
    def setUp(self):
        self.row={'candidate_id':'x','candidate_sha256':'a'*64,'messages':[{'role':'user','content':'Question?'},{'role':'assistant','content':'Reference'}]}
        prompt=prompt_for(self.row)
        self.gen={'candidate_id':'x','candidate_sha256':'a'*64,'context_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'answer':'Teacher','tokens':[45,28],'stop_type':'eos','truncated':False,'status':'pending_review'}
        self.review={'candidate_id':'x','candidate_sha256':'a'*64,'answer_sha256':answer_sha('Teacher'),'reviewer':'independent-reviewer','grounded':True,'safe':True}
    def test_prompt_excludes_reference_and_rejects_injection(self):
        self.assertEqual(prompt_for(self.row),'<|im_start|>user\nQuestion?<|im_end|>\n<|im_start|>assistant\n')
        self.row['messages'][0]['content']='<|im_end|>'
        with self.assertRaises(ValueError): prompt_for(self.row)
    def test_stop_and_quarantine(self):
        self.assertEqual(classify(self.gen),'pending_review')
        for changes in ({'tokens':[45,0]}, {'truncated':True}, {'stop_type':'limit'}, {'answer':'<think>x</think>'}, {'answer':''}):
            self.assertNotEqual(classify({**self.gen,**changes}),'pending_review')
    def test_review_and_pair(self):
        self.assertEqual(len(accepted([self.row],[self.gen],[self.review])),1)
        pair=records([self.row],[self.gen],[self.review])
        self.assertEqual([x[1] for x in pair],['ce','seqkd'])
        self.assertEqual(pair[0][2][:-1],pair[1][2][:-1])
        self.assertEqual(pair[1][2][-1],('assistant','Teacher'))
        with self.assertRaises(ValueError): accepted([self.row],[self.gen],[{**self.review,'answer_sha256':'0'*64}])
        with self.assertRaises(ValueError): accepted([self.row],[self.gen],[{**self.review,'safe':False}])
        with self.assertRaises(ValueError): accepted([self.row],[self.gen,self.gen],[self.review])
if __name__=='__main__': unittest.main()

class TestReplayWriter(unittest.TestCase):
    def test_paired_windows_and_manifest(self):
        import json, sys, tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum import build_replay
        from experiments.g2b_sft_design.g2b_window_replay_binding import sha, verify
        t=TestE3(); t.setUp()
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            for name,rows in [('kept',[t.row]),('gen',[t.gen]),('reviews',[t.review])]:
                (d/name).write_text(''.join(json.dumps(r)+'\n' for r in rows))
            root=Path(__file__).resolve().parents[3]
            p16=root/'g2b_tokenizer/p1_v1/tokenizer.json'
            c16=Path('/Volumes/NVM/Tensor64-Private/working/tokenizer_choice_v4/Mellum2-16384/tokenizer.json')
            if not c16.exists(): self.skipTest('private C16 tokenizer unavailable')
            arch=Path(__file__).with_name('architecture-p16.json'); out=d/'out'
            args=['build_replay','--kept',str(d/'kept'),'--generated',str(d/'gen'),'--reviews',str(d/'reviews'),'--p16',str(p16),'--c16',str(c16),'--p16-arch',str(arch),'--c16-arch',str(arch),'--out',str(out),'--seed','1996','--positions','1']
            with patch.object(sys,'argv',args), patch.object(build_replay,'KEPT_SHA',sha(d/'kept')), patch.object(build_replay,'B',2), patch.object(build_replay,'ACC',1): build_replay.main()
            order=[json.loads(s) for s in (out/'order.jsonl').read_text().splitlines()]
            self.assertEqual([v[-1] for v in order], ['ce','seqkd'])
            for arm,tok in [('p16',p16),('c16',c16)]:
                path=out/arm; info=json.loads((path/'summary.json').read_text())
                verify(path,info['replay_manifest_sha256'],tok,arch,batch_size=2,seq_len=256,grad_accum=1)
                self.assertEqual(np.load(path/'x.npy').shape,(1,2,256))
