import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import forge as f

class ForgeTests(unittest.TestCase):
    def setUp(self):
        self.sources=f.read_jsonl(f.ROOT/'examples'/'fixture_sources.jsonl')
        self.packet,self.instructions=f.make_packet(self.sources,['fixture-ultra'],'qa',2,batch_label='test')
        pid=self.packet['packet_id']
        self.response={'records':[
            {'candidate_id':pid+'-001','record_type':'qa','topic':'ultra_persona','skill':'identity','difficulty':1,'style':'plain','truth_mode':'persona_policy',
             'messages':[{'role':'user','content':'Who are you?'},{'role':'assistant','content':"I'm Ultra, the Nintendo 64 console herself."}],
             'evidence':[{'source_id':'fixture-ultra','quote':'Ultra is the Nintendo 64 console herself, personified as a female character.','target_span':'the Nintendo 64 console herself'}],'parent_candidate_id':None},
            {'candidate_id':pid+'-002','record_type':'qa','topic':'ultra_persona','skill':'limits','difficulty':2,'style':'ultra','truth_mode':'persona_policy',
             'messages':[{'role':'user','content':'Can you see my shirt?'},{'role':'assistant','content':"I can't see your shirt through this conversation. Describe it, and I'll work with what you tell me."}],
             'evidence':[{'source_id':'fixture-ultra','quote':'This conversational demo does not give her sight of the visitor or memory of earlier sessions.','target_span':"I can't see your shirt through this conversation."}],'parent_candidate_id':None}
        ]}
    def normalize(self):
        return f.normalize_drafts(self.packet,self.response,'authored-unit-fixture-not-model')
    def review(self,drafts=None):
        drafts=drafts or self.normalize()
        raw={'reviews':[{'candidate_id':c['candidate_id'],'candidate_sha256':c['candidate_sha256'],'verdict':'accept','checks':{k:True for k in f.CHECKS},'scores':{k:4 for k in ('correctness','coherence','usefulness','voice')},'defects':[]} for c in drafts['candidates']]}
        return f.accept_reviews(drafts,raw,'unit-fixture-only'),raw
    def test_good_packet_and_drafts(self):
        d=self.normalize();self.assertEqual(len(d['candidates']),2);self.assertFalse(d['semantic_factuality_verified'])
    def test_no_inference_or_network_entrypoint(self):
        s=(f.ROOT/'forge.py').read_text()
        for forbidden in ('import requests','import httpx','import subprocess','import torch','import openai'):
            self.assertNotIn(forbidden,s)
    def test_exact_count_enforced(self):
        self.response['records'].pop()
        with self.assertRaises(f.ForgeError):self.normalize()
    def test_model_cannot_assign_split(self):
        self.response['records'][0]['role']='train'
        with self.assertRaises(f.ForgeError):self.normalize()
    def test_injected_system_message_rejected(self):
        self.response['records'][0]['messages'][0]['role']='system'
        with self.assertRaises(f.ForgeError):self.normalize()
    def test_thinking_tokens_rejected(self):
        self.response['records'][0]['messages'][1]['content']='<think>hidden</think> Ultra'
        with self.assertRaises(f.ForgeError):self.normalize()
    def test_fabricated_quote_rejected(self):
        self.response['records'][0]['evidence'][0]['quote']='She can see all visitors.'
        with self.assertRaisesRegex(f.ForgeError,'fabricated evidence'):self.normalize()
    def test_quote_must_point_to_answer_span(self):
        self.response['records'][0]['evidence'][0]['target_span']='not in this answer'
        with self.assertRaises(f.ForgeError):self.normalize()
    def test_no_evidence_for_identity_rejected(self):
        self.response['records'][0]['evidence']=[]
        with self.assertRaises(f.ForgeError):self.normalize()
    def test_no_source_hash_reassignment(self):
        self.sources[1]['text']+=' extra'
        with self.assertRaisesRegex(f.ForgeError,'SHA mismatch'):f.validate_sources(self.sources)
    def test_same_concept_cannot_cross_roles(self):
        copy_source=dict(self.sources[1],source_id='other',role='selection')
        with self.assertRaises(f.ForgeError):f.validate_sources(self.sources+[copy_source])
    def test_no_lockbox_even_in_evaluation_mode(self):
        self.sources[1]['role']='lockbox'
        with self.assertRaises(f.ForgeError):f.make_packet(self.sources,['fixture-ultra'],'qa',2,purpose='evaluation')
    def test_selection_not_training_packet(self):
        self.sources[1]['role']='selection'
        with self.assertRaises(f.ForgeError):f.make_packet(self.sources,['fixture-ultra'],'qa',2)
    def test_eval_packet_allowed_but_never_train_export(self):
        self.sources[1]['role']='selection';self.packet,_=f.make_packet(self.sources,['fixture-ultra'],'qa',2,purpose='evaluation')
        for i,r in enumerate(self.response['records'],1):r['candidate_id']=self.packet['packet_id']+f'-{i:03d}'
        bundle,_=self.review();rows,_=f.exports([bundle],'train',lambda x:10,'a'*64,True)
        self.assertEqual(rows,[])
    def test_source_approval_required(self):
        self.sources[1]['approved_for_training']=False
        with self.assertRaises(f.ForgeError):f.make_packet(self.sources,['fixture-ultra'],'qa',2)
    def test_question_plans_are_not_targets(self):
        packet,_=f.make_packet(self.sources,['fixture-ultra'],'questions',1)
        result=f.normalize_questions(packet,{'questions':[{'question':'Who is Ultra?','skill':'identity','needed_source_ids':['fixture-ultra'],'answer_points':['the console herself'],'difficulty':1}]})
        self.assertFalse(result['training_eligible'])
    def test_stale_review_after_repair_rejected(self):
        d=self.normalize();_,r=self.review(d);r['reviews'][0]['candidate_sha256']='0'*64
        with self.assertRaisesRegex(f.ForgeError,'stale'):f.accept_reviews(d,r,'critic')
    def test_accept_cannot_contradict_critic(self):
        d=self.normalize();_,r=self.review(d);r['reviews'][0]['checks']['grounded']=False
        with self.assertRaises(f.ForgeError):f.accept_reviews(d,r,'critic')
    def test_critic_must_cover_every_candidate(self):
        d=self.normalize();_,r=self.review(d);r['reviews'].pop()
        with self.assertRaises(f.ForgeError):f.accept_reviews(d,r,'critic')
    def test_fixtures_cannot_enter_training_by_default(self):
        b,_=self.review();rows,r=f.exports([b],'train',lambda x:10,'a'*64)
        self.assertEqual(rows,[]);self.assertEqual(len(r['rejected']),2)
    def test_fixture_export_keeps_ineligible_flag(self):
        b,_=self.review();rows,r=f.exports([b],'train',lambda x:10,'a'*64,True)
        self.assertEqual(len(rows),2);self.assertFalse(any(x['teacher_scoring_candidate'] for x in rows))
        self.assertTrue(all(x['release_state']=='FIXTURE_ONLY' for x in rows))
    def test_export_rows_carry_difficulty_and_skill_for_curriculum_cells(self):
        b,_=self.review();rows,r=f.exports([b],'train',lambda x:10,'a'*64,True)
        self.assertEqual([(x['skill'],x['difficulty'],x['record_type']) for x in rows],[('identity',1,'qa'),('limits',2,'qa')])
        self.assertEqual(r['difficulty_counts'],{'1':1,'2':1})
    def test_unmeasured_tokens_not_ready_for_teacher(self):
        self.packet['sources'][0]['fixture_only']=False;self.packet=f.seal(self.packet,'packet_sha256')
        b,_=self.review();rows,_=f.exports([b],'train')
        self.assertEqual(rows[0]['release_state'],'TOKENIZER_CHECK_REQUIRED')
    def test_answer_token_budget(self):
        b,_=self.review();rows,r=f.exports([b],'train',lambda x:97,'a'*64,True)
        self.assertEqual(rows,[]);self.assertTrue(all(x['reason']=='token_budget' for x in r['rejected']))
    def test_bound_sources_not_in_student_context(self):
        b,_=self.review();rows,_=f.exports([b],'train',lambda x:10,'a'*64,True)
        text=json.dumps(rows[0]['messages'])
        self.assertNotIn('BOUND SOURCE',text);self.assertNotIn('evidence',text)
        self.assertEqual(rows[0]['messages'][0]['role'],'user')
        self.assertEqual(rows[0]['loss_roles'],['assistant'])
    def test_system_prompt_only_for_persona_dialogue(self):
        b,_=self.review();seen=[]
        rows,_=f.exports([b],'train',lambda text:seen.append(text) or 10,'a'*64,True)
        self.assertIsNone(self.packet['system_prompt_for_student'])
        self.assertEqual([m['role'] for m in rows[0]['messages']],['user','assistant'])
        self.assertEqual(rows[1]['messages'][0],{'role':'system','content':f.SYSTEM_PROMPT})
        self.assertIsNone(rows[0]['template_sha256'])
        self.assertEqual(rows[0]['system_prompt_policy'],'none')
        self.assertEqual(rows[1]['template_sha256'],f.text_sha(f.SYSTEM_PROMPT))
        self.assertEqual(rows[1]['system_prompt_policy'],'forge_persona_only')
        self.assertNotIn(f.SYSTEM_PROMPT,seen[1])
        self.assertIn(f.SYSTEM_PROMPT,seen[3])
        parents=self.normalize()['candidates']
        persona,_=f.make_packet(self.sources,['fixture-ultra'],'persona',2,parents=parents)
        self.assertEqual(persona['system_prompt_for_student'],f.SYSTEM_PROMPT)
    def test_no_fake_cache_claim(self):
        b,_=self.review();rows,r=f.exports([b],'train',lambda x:10,'a'*64,True)
        self.assertTrue(r['output_is_not_logits']);self.assertFalse(r['gpu_launch_authorized'])
        self.assertTrue(all(x['native_teacher_cache_ready'] is False for x in rows))
    def test_persona_rewrite_requires_bound_parent(self):
        with self.assertRaises(f.ForgeError):f.make_packet(self.sources,['fixture-ultra'],'persona',2)
        parents=self.normalize()['candidates'];p,_=f.make_packet(self.sources,['fixture-ultra'],'persona',2,parents=parents)
        self.assertEqual(len(p['parent_candidates']),2)
    def test_persona_parent_cross_split_rejected(self):
        parents=self.normalize()['candidates'];parents[0]['role']='confirmation';parents[0]=f.seal(parents[0],'candidate_sha256')
        with self.assertRaises(f.ForgeError):f.make_packet(self.sources,['fixture-ultra'],'persona',2,parents=parents)
    def test_split_stable_and_family_joined(self):
        rows=[dict(self.sources[1],role='unassigned'),dict(self.sources[1],source_id='s2',role='unassigned')]
        a=f.grouped_split(rows,'fixed');b=f.grouped_split(rows,'fixed')
        self.assertEqual(a,b);self.assertEqual(a[0]['role'],a[1]['role'])
    def test_explicit_source_role_never_overwritten(self):
        out=f.grouped_split(self.sources,'different');self.assertTrue(all(x['role']=='train' for x in out))
    def test_json_duplicate_keys_and_nan_rejected(self):
        for value in ('{"role":"train","role":"selection"}','{"x":NaN}'):
            with self.assertRaises(f.ForgeError):f.loads(value)
    def test_new_write_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';f.new_write(p,'old')
            with self.assertRaises(FileExistsError):f.new_write(p,'new')
            self.assertEqual(p.read_text(),'old')
    def test_review_prompt_contains_actual_hashes(self):
        d=self.normalize();prompt=f.review_prompt(d)
        self.assertIn(d['candidates'][0]['candidate_sha256'],prompt)
        self.assertIn(self.sources[1]['text'],prompt)
    def test_sealed_bundle_tampering_rejected(self):
        b,_=self.review();b['reviewer']='different'
        with self.assertRaises(f.ForgeError):f.exports([b],'train')
    def test_cross_bundle_duplicate_rejected(self):
        b,_=self.review()
        with self.assertRaises(f.ForgeError):f.exports([b,b],'train')

    def test_persona_policy_cannot_certify_world_fact(self):
        self.response['records'][0]['truth_mode']='factual'
        with self.assertRaisesRegex(f.ForgeError,'cannot certify'):self.normalize()
    def test_same_text_different_family_cannot_cross_split(self):
        r=dict(self.sources[1],source_id='renamed',source_group='unrelated',fact_cluster='different',role='confirmation')
        with self.assertRaisesRegex(f.ForgeError,'normalized source'):f.validate_sources(self.sources+[r])
    def test_factual_source_cannot_be_story_premise_without_explicit_fiction(self):
        with self.assertRaisesRegex(f.ForgeError,'invented premise'):f.make_packet(self.sources,['fixture-ultra'],'stories',1)
    def test_max_batch_bounded(self):
        with self.assertRaises(f.ForgeError):f.make_packet(self.sources,['fixture-ultra'],'qa',1000)
    def test_tokenizer_hash_checked_before_import(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tokenizer.json';p.write_text('{}')
            with self.assertRaisesRegex(f.ForgeError,'SHA mismatch'):f.load_tokenizer(p,'0'*64)
    def test_plain_prose_single_target_supported(self):
        p,_=f.make_packet(self.sources,['fixture-forest'],'stories',1)
        row={'candidate_id':p['packet_id']+'-001','record_type':'story','topic':'english_short_stories','skill':'cause_effect','difficulty':1,'style':'plain','truth_mode':'fiction',
             'messages':[{'role':'assistant','content':'Pip walked in little circles while Nessa read the sign. The lantern kept glowing. Soon they found the sheltered meeting place.'}],
             'evidence':[],'parent_candidate_id':None}
        d=f.normalize_drafts(p,{'records':[row]},'hand-authored-fixture')
        self.assertEqual(d['candidates'][0]['format'],'prose')

if __name__=='__main__':unittest.main()
