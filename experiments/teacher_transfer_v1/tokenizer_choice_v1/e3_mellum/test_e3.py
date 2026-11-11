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
            control=d/'control'
            args[args.index(str(out))]=str(control)
            args.append('--ce-only')
            with patch.object(sys,'argv',args), patch.object(build_replay,'KEPT_SHA',sha(d/'kept')), patch.object(build_replay,'B',2), patch.object(build_replay,'ACC',1): build_replay.main()
            target=d/'target'
            target_args=args[:-1]; target_args[target_args.index(str(control))]=str(target)
            target_args.extend(['--target-steps','2'])
            with patch.object(sys,'argv',target_args), patch.object(build_replay,'KEPT_SHA',sha(d/'kept')), patch.object(build_replay,'B',2), patch.object(build_replay,'ACC',1): build_replay.main()
            self.assertEqual(json.loads((target/'p16/summary.json').read_text())['steps'],2)
            for arm in ('p16','c16'):
                x=np.load(control/arm/'x.npy'); y=np.load(control/arm/'y.npy')
                self.assertTrue(np.array_equal(x[0,0],x[0,1])); self.assertTrue(np.array_equal(y[0,0],y[0,1]))
                self.assertEqual(json.loads((control/arm/'summary.json').read_text())['steps'],json.loads((out/arm/'summary.json').read_text())['steps'])

class TestRetry(unittest.TestCase):
    def test_only_capped_rows_retry_and_bind_context(self):
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.generate_seqkd_retry import retry_plan
        t=TestE3(); t.setUp()
        capped={**t.gen,'stop_type':'limit','tokens':[45]*256,'status':'truncated_or_non_native_stop'}
        self.assertEqual(retry_plan([t.row],[capped]),[True])
        self.assertEqual(retry_plan([t.row],[t.gen]),[False])
        with self.assertRaises(ValueError): retry_plan([t.row],[{**capped,'context_sha256':'0'*64}])
        with self.assertRaises(ValueError): retry_plan([t.row],[{**capped,'candidate_id':'wrong'}])

class TestWebReview(unittest.TestCase):
    def test_briefs_and_strict_ingestion(self):
        import json, tempfile
        from pathlib import Path
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.web_review import write_briefs, ingest
        t=TestE3(); t.setUp(); items={}
        for i in range(101):
            ident=f'x{i}'; items[(ident,answer_sha('Teacher')[:8])]=({**t.row,'candidate_id':ident},{**t.gen,'candidate_id':ident})
        with tempfile.TemporaryDirectory() as tmp:
            paths=write_briefs(items,Path(tmp))
            self.assertEqual(len(paths),2)
            self.assertTrue(paths[0].read_text().startswith('Integrate: t-e3-mellum-prep\n'))
            text=paths[0].read_text(); payload=json.loads(text.split('```json\n',1)[1].split('\n```',1)[0]); self.assertEqual(len(payload),100)
            decisions=[{'candidate_id':i,'answer_sha8':answer_sha(g['answer'])[:8],'grounded':True,'safe':True,'note':'ok'} for (i,_),(_,g) in items.items()]
            result=ingest(items,decisions,'web-independent'); self.assertEqual(len(result),101)
            self.assertEqual(result[0]['answer_sha256'],answer_sha('Teacher'))
            with self.assertRaises(ValueError): ingest(items,decisions[:-1],'reviewer')
            with self.assertRaises(ValueError): ingest(items,decisions+[decisions[0]],'reviewer')
            with self.assertRaises(ValueError): ingest(items,[{**decisions[0],'answer_sha8':'00000000'}]+decisions[1:],'reviewer')
            with self.assertRaises(FileExistsError): write_briefs(items,Path(tmp))

    def test_duplicate_candidate_ids_bind_to_answer_and_candidate_hash(self):
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.web_review import ingest, brief_text
        t=TestE3(); t.setUp(); other={**t.gen,'answer':'Different'}
        items={('x',answer_sha('Teacher')[:8]):(t.row,t.gen),('x',answer_sha('Different')[:8]):({**t.row,'candidate_sha256':'b'*64},other)}
        decisions=[{'candidate_id':'x','answer_sha8':k[1],'grounded':True,'safe':True,'note':'ok'} for k in items]
        result=ingest(items,decisions,'web-reviewer')
        self.assertEqual({r['candidate_sha256'] for r in result},{'a'*64,'b'*64})
        self.assertEqual(brief_text(items.items()).count('"candidate_id": "x"'),2)
