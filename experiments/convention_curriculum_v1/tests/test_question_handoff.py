import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import forge as f

class QuestionHandoffTests(unittest.TestCase):
    def setUp(self):
        self.sources=f.read_jsonl(f.ROOT/'examples'/'fixture_sources.jsonl')
        self.qpacket,_=f.make_packet(self.sources,['fixture-ultra'],'questions',1,batch_label='question-test')
        self.plan=f.normalize_questions(self.qpacket,{'questions':[{
            'question':'Who is Ultra?','skill':'identity','needed_source_ids':['fixture-ultra'],
            'answer_points':['The Nintendo 64 console herself'],'difficulty':1}]})
        self.packet,self.instructions=f.answer_packet_from_questions(self.qpacket,self.plan)
        self.raw={'records':[{'candidate_id':self.packet['packet_id']+'-001',
            'record_type':'qa','topic':'ultra_persona','skill':'identity','difficulty':1,
            'style':'plain','truth_mode':'persona_policy',
            'messages':[{'role':'user','content':'Who is Ultra?'},
                        {'role':'assistant','content':'Ultra is the Nintendo 64 console herself.'}],
            'evidence':[{'source_id':'fixture-ultra',
                        'quote':'Ultra is the Nintendo 64 console herself, personified as a female character.',
                        'target_span':'the Nintendo 64 console herself'}],
            'parent_candidate_id':None}]}
    def test_valid_plan_preserves_sources_role_and_question_ids(self):
        f.check_seal(self.plan,'question_plan_sha256')
        f.check_seal(self.packet,'packet_sha256')
        self.assertEqual(self.packet['sources'],self.qpacket['sources'])
        self.assertEqual(self.packet['role'],self.qpacket['role'])
        self.assertIn('ANSWER THE BOUND QUESTION PLAN',self.instructions)
        d=f.normalize_drafts(self.packet,self.raw,'unit-fixture-not-inference')
        self.assertEqual(d['candidates'][0]['question_id'],self.plan['questions'][0]['question_id'])
        self.assertEqual(d['candidates'][0]['question_plan_sha256'],self.plan['question_plan_sha256'])
    def test_tampered_question_plan_rejected(self):
        p=copy.deepcopy(self.plan);p['questions'][0]['question']='An unrelated question?'
        with self.assertRaises(f.ForgeError):f.answer_packet_from_questions(self.qpacket,p)
    def test_resealed_source_mismatch_rejected(self):
        p=copy.deepcopy(self.plan);p['packet_sha256']='0'*64;p=f.seal(p,'question_plan_sha256')
        with self.assertRaisesRegex(f.ForgeError,'mismatch'):f.answer_packet_from_questions(self.qpacket,p)
    def test_resealed_id_reassignment_rejected(self):
        p=copy.deepcopy(self.plan);p['questions'][0]['question_id']='unrelated';p=f.seal(p,'question_plan_sha256')
        with self.assertRaisesRegex(f.ForgeError,'changed'):f.answer_packet_from_questions(self.qpacket,p)
    def test_writer_cannot_replace_visitor_question(self):
        self.raw['records'][0]['messages'][0]['content']='What do you eat?'
        with self.assertRaisesRegex(f.ForgeError,'planned visitor'):f.normalize_drafts(self.packet,self.raw,'fixture')
    def test_writer_cannot_change_plan_into_story(self):
        self.raw['records'][0]['record_type']='story'
        with self.assertRaisesRegex(f.ForgeError,'single-turn QA'):f.normalize_drafts(self.packet,self.raw,'fixture')
    def test_writer_preserves_skill_and_difficulty(self):
        self.raw['records'][0]['difficulty']=3
        with self.assertRaisesRegex(f.ForgeError,'skill/difficulty'):f.normalize_drafts(self.packet,self.raw,'fixture')
    def test_selection_stays_selection(self):
        sources=copy.deepcopy(self.sources)
        for row in sources:row['role']='selection'
        qp,_=f.make_packet(sources,['fixture-ultra'],'questions',1,purpose='evaluation')
        plan=f.normalize_questions(qp,{'questions':[{k:v for k,v in self.plan['questions'][0].items()
                      if k in ('question','skill','needed_source_ids','answer_points','difficulty')}]})
        packet,_=f.answer_packet_from_questions(qp,plan)
        self.assertEqual(packet['role'],'selection');self.assertEqual(packet['purpose'],'evaluation')
    def test_question_plan_is_never_training_label(self):
        self.assertFalse(self.plan['training_eligible'])
        with self.assertRaises(f.ForgeError):f.normalize_drafts(self.qpacket,self.raw,'fixture')

if __name__=='__main__':unittest.main()
