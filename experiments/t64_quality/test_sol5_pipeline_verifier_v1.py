"""Host-only mutations of a CRC-valid full-context/accounting SRAM fixture."""
import hashlib,json,struct,tempfile,unittest,zlib
from pathlib import Path
from experiments.t64_quality.verify_sol5_pipeline_sram_v1 import verify

STAGES='embed norm quant gemv epilogue rope kvstore aquant akey asoft aval afin act head argmax engram'.split()
def sha(b):return hashlib.sha256(b).hexdigest()

class Sol5Verifier(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)
        self.files={n:self.p/n for n in ['sram','rom','manifest','elf','expected']}
        self.exp={'blob_sha256':'b'*64,'oracle':'unmodified_committed_SOL4_C_CPU_backend','results':[{'name':'fixture','ids':list(range(128)),'tokens':[23],'logit_crc32':['1234abcd']}]}
        oracle_sha=sha(json.dumps(self.exp).encode())
        sources={'test_fixture.c':'a'*64,'expected.json':oracle_sha};fp=sha(json.dumps(sources,sort_keys=True).encode());bid='t64rom1:e2e'+fp[:20]
        rom=bytearray(4096);rom[:4]=bytes.fromhex('801f0705');rom[0x3b:0x3e]=b'NZL';rom[256:256+len(bid)]=bid.encode()
        elf=b'host-test-elf';self.files['rom'].write_bytes(rom);self.files['elf'].write_bytes(elf)
        ids=list(range(128));pbin=b'T64PRM01'+struct.pack('>III',1,1,128)+b''.join(struct.pack('>H',x) for x in ids)
        self.meta={'schema':'tensor64-e2e-decoder-build-v1','rom_build_id':bid,'rom_sha256':sha(rom),'rom_bytes':len(rom),
            'elf_sha256':sha(elf),'harness':'sol5_full_context_v1','full_context':128,'gen_tokens':1,'n_prompts':1,
            'weights_sha256':'b'*64,'weights_crc32':'12345678','prompts_sha256':sha(pbin),'prompts_crc32':f'{zlib.crc32(pbin)&0xffffffff:08x}',
            'source_sha256':sources,'source_fingerprint':fp,'expected_sha256':oracle_sha,'physical_upload_performed':False,'physical_measurement_taken':False,
            'profile_contract':{'norm':'fused_rmsnorm_quant_including_setup_and_scale_handoff','quant':'standalone_only','embed':'token_plus_step_embeddings','act':'swiglu_plus_both_residuals'}}

        self.rows=['META,rom_build_id='+bid,'META,schema=e2e_decoder_v1',
            'T64BENCH,START,rdram_bytes=8388608,expansion_pak=1,ticks_per_sec=46875000',
            f'T64BENCH,E2E_SETUP,weights_crc32=12345678,prompts_crc32={self.meta["prompts_crc32"]},n_prompts=1,gen_tokens=1,load_ticks=1',
            'T64BENCH,SOL5_CONTRACT,norm=fused_rmsnorm_quant,quant=standalone_only,profile=complete_fused_call,context=128,embed=token_plus_step,act=swiglu_plus_both_residuals',
            'T64BENCH,E2E_CANARY,gemv_bad=0,key_bad=0,value_bad=0,guards=1',
            'T64BENCH,E2E_TOK,p=0,i=0,id=23,crc=1234abcd,start=100,end=110,ticks=10,ctx=128',
            'T64BENCH,E2E_PROMPT,p=0,len=128,gen=1,prefill_ticks=1000,decode_ticks=10',
            'T64BENCH,E2E_STAGES,p=0,scope=prefill,tokens=127,'+','.join(f'{s}={2 if s!="engram" else 0}' for s in STAGES),
            'T64BENCH,E2E_STAGES,p=0,scope=decode,tokens=1,'+','.join(f'{s}={5 if s=="gemv" else 0}' for s in STAGES),
            'T64BENCH,SOL5_ACCOUNT,p=0,scope=prefill,tokens=127,total_ticks=1000,stage_ticks=30,unattributed_ticks=970',
            'T64BENCH,SOL5_ACCOUNT,p=0,scope=decode,tokens=1,total_ticks=10,stage_ticks=5,unattributed_ticks=5',
            'T64BENCH,E2E_HEAP,rdram_accounted_highwater_bytes=6000000',
            'T64BENCH,E2E_GUARDS,passed=1','T64BENCH,E2E_AUX_FINAL,ready=1,irq_count=1,last_message=00000000',
            'STATUS,e2e_decoder,passed','T64BENCH,E2E_DECODER_DONE,1']
        self.save()

    def save(self):
        body=('\n'.join(self.rows)+'\n').encode()
        envelope=b'T64HW02\x00'+struct.pack('>6I',len(body),zlib.crc32(body)&0xffffffff,0x444f4e45,2,46875000,2)
        self.files['sram'].write_bytes((envelope+body).ljust(32768,b'\x00'))
        self.files['manifest'].write_text(json.dumps(self.meta));self.files['expected'].write_text(json.dumps(self.exp))

    def run_verify(self):
        f=self.files;return verify(f['sram'],f['rom'],f['manifest'],f['elf'],f['expected'])

    def change(self,old,new):
        self.rows=[r.replace(old,new) for r in self.rows];self.save()

    def rebind_oracle(self):
        """Simulate a newly built ROM whose identity binds the changed fixture oracle."""
        old=self.meta['rom_build_id'];digest=sha(json.dumps(self.exp).encode())
        self.meta['expected_sha256']=digest;self.meta['source_sha256']['expected.json']=digest
        fp=sha(json.dumps(self.meta['source_sha256'],sort_keys=True).encode());new='t64rom1:e2e'+fp[:20]
        self.meta['source_fingerprint']=fp;self.meta['rom_build_id']=new
        data=self.files['rom'].read_bytes().replace(old.encode(),new.encode());self.files['rom'].write_bytes(data);self.meta['rom_sha256']=sha(data)
        self.rows=[r.replace(old,new) for r in self.rows];self.save()

    def select_softmax(self):
        self.meta['softmax_contract']='q8_bf_v1';self.exp['softmax_contract']='q8_bf_v1'
        self.exp['oracle']='SOL5_fixed_softmax_contract_CPU_with_local_relative_L1_gate_0.006'
        self.rows.append('T64BENCH,SOL5_SOFTMAX_CANARY,passed=1,contract=q8_bf_v1,bound_local_relative_l1=0.006');self.rebind_oracle()

    def select_norm(self):
        self.meta['norm_contract']='q14_bfp_v1';self.exp['norm_contract']='q14_bfp_v1'
        self.exp['oracle']='SOL5_fixed_norm_C_CPU_backend_with_local_relative_L1_gate_0.006'
        self.rows.append('T64BENCH,SOL5_NORM_CANARY,passed=1,contract=q14_bfp_v1,bound_local_relative_l1=0.006');self.rebind_oracle()

    def select_rope(self):
        self.meta['rope_contract']='q14_q15_v1';self.exp['rope_contract']='q14_q15_v1'
        self.exp['oracle']='SOL5_fixed_rope_C_CPU_backend_with_local_relative_L1_gate_0.006'
        self.rows.append('T64BENCH,SOL5_ROPE_CANARY,passed=1,contract=q14_q15_v1,bound_local_relative_l1=0.006,invalid_rejected=1');self.rebind_oracle()

    def test_accepts_declared_rope_contract(self):
        self.select_rope();self.assertEqual(self.run_verify()['status'],'accepted_bit_exact')
    def test_rejects_missing_rope_invalid_case(self):
        self.select_rope();self.change('invalid_rejected=1','invalid_rejected=0')
        with self.assertRaises(ValueError):self.run_verify()

    def select_swiglu(self):
        self.meta['swiglu_contract']='prepared_q14_bf32_v2';self.exp['swiglu_contract']='prepared_q14_bf32_v2'
        self.exp['oracle']='SOL5_fixed_swiglu_C_CPU_backend_with_local_relative_L1_gate_0.006'
        self.rows.append('T64BENCH,SOL5_SWIGLU_CANARY,passed=1,contract=prepared_q14_bf32_v2,bound_local_relative_l1=0.006,tail_guards=1');self.rebind_oracle()

    def select_quant(self):
        self.meta['quant_contract']='q24_standalone_v1';self.exp['quant_contract']='q24_standalone_v1'
        self.exp['oracle']='SOL5_fixed_quant_C_CPU_backend_with_local_relative_L1_gate_0.006'
        self.rows.append('T64BENCH,SOL5_QUANT_CANARY,passed=1,contract=q24_standalone_v1,bound_local_relative_l1=0.006,tail_guards=1,invalid_rejected=1');self.rebind_oracle()

    def test_accepts_declared_quant_contract(self):
        self.select_quant();self.assertEqual(self.run_verify()['status'],'accepted_bit_exact')
    def test_rejects_missing_quant_invalid_case(self):
        self.select_quant();self.change('invalid_rejected=1','invalid_rejected=0')
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_quant_oracle_precision_mismatch(self):
        self.select_quant();self.exp['quant_contract']='SOL4_FP32';self.rebind_oracle()
        with self.assertRaises(ValueError):self.run_verify()

    def test_accepts_declared_swiglu_contract(self):
        self.select_swiglu();self.assertEqual(self.run_verify()['status'],'accepted_bit_exact')
    def test_accepts_direct_swiglu_execution(self):
        self.select_swiglu();self.meta['swiglu_execution']='direct_fp32_rsp'
        self.rows.append('T64BENCH,SOL5_SWIGLU_DIRECT_CANARY,passed=1,tail_guards=1,invalid_rejected=1')
        self.save()
        self.assertIn('on RSP',self.run_verify()['swiglu_contract'])
    def test_rejects_direct_swiglu_without_target_canary(self):
        self.select_swiglu();self.meta['swiglu_execution']='direct_fp32_rsp'
        self.save()
        with self.assertRaises(ValueError):self.run_verify()
    def select_fusion(self):
        self.select_swiglu();self.select_quant()
        self.meta['swiglu_execution']='integer_bfp24_quant_one_fence'
        self.meta['profile_contract']['act']='swiglu_plus_both_residuals_and_ffn_quant'
        self.rows=[r.replace('act=swiglu_plus_both_residuals','act=swiglu_plus_both_residuals_and_ffn_quant') for r in self.rows]
        self.rows.append('T64BENCH,SOL5_SWIGLU_DIRECT_CANARY,passed=1,tail_guards=1,invalid_rejected=1')
        self.rows.append('T64BENCH,SOL5_FUSION_CANARY,passed=1,staging=integer_bfp24,fences=1,stage_bits=1,tail_guards=1,invalid_rejected=1')
        self.save()
    def test_accepts_fused_integer_dataflow(self):
        self.select_fusion();self.assertIn('down GEMV consumes codes directly',self.run_verify()['swiglu_contract'])
    def test_rejects_missing_fusion_canary(self):
        self.select_fusion();self.rows=[r for r in self.rows if not r.startswith('T64BENCH,SOL5_FUSION_CANARY,')]
        self.save()
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_fusion_without_q24_contract(self):
        self.select_fusion();self.meta['quant_contract']='SOL4_FP32';self.save()
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_unknown_swiglu_execution(self):
        self.select_swiglu();self.meta['swiglu_execution']='unknown'
        self.save()
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_swiglu_tail_guard_failure(self):
        self.select_swiglu();self.change('tail_guards=1','tail_guards=0')
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_swiglu_oracle_precision_mismatch(self):
        self.select_swiglu();self.exp['swiglu_contract']='SOL4_FP32';self.rebind_oracle()
        with self.assertRaises(ValueError):self.run_verify()

    def test_accepts_declared_softmax_contract(self):
        self.select_softmax();self.assertEqual(self.run_verify()['status'],'accepted_bit_exact')
    def test_rejects_missing_softmax_canary(self):
        self.select_softmax();self.rows=[r for r in self.rows if not r.startswith('T64BENCH,SOL5_SOFTMAX_CANARY,')];self.save()
        with self.assertRaises(ValueError):self.run_verify()
    def test_accepts_declared_norm_contract(self):
        self.select_norm();self.assertEqual(self.run_verify()['status'],'accepted_bit_exact')
    def test_rejects_missing_norm_canary(self):
        self.select_norm();self.rows=[r for r in self.rows if not r.startswith('T64BENCH,SOL5_NORM_CANARY,')];self.save()
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_relabelled_precision_oracle(self):
        self.exp['oracle']='SOL5_fixed_softmax_contract_CPU_with_local_relative_L1_gate_0.006';self.rebind_oracle()
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_expected_swap_even_if_manifest_digest_updated(self):
        self.exp['results'][0]['tokens'][0]=24;self.meta['expected_sha256']=sha(json.dumps(self.exp).encode());self.save()
        with self.assertRaises(ValueError):self.run_verify()

    def test_accepts_complete_fixture(self):self.assertEqual(self.run_verify()['status'],'accepted_bit_exact')
    def test_requires_declared_video_heartbeat_evidence(self):
        self.meta['video_heartbeat_hz']=1;self.save()
        with self.assertRaises(ValueError):self.run_verify()
    def test_accepts_video_heartbeat_evidence(self):
        self.meta['video_heartbeat_hz']=1
        self.rows.append('T64BENCH,SOL5_VIDEO,hz=1,width=256,height=240,framebuffer_bytes=122880,beats=3,irq_ticks=1200');self.save()
        self.assertEqual(self.run_verify()['video']['beats'],'3')
    def test_rejects_wrong_context(self):
        self.change('ticks=10,ctx=128','ticks=10,ctx=127')
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_crc_valid_accounting_error(self):
        self.change('stage_ticks=5,unattributed_ticks=5','stage_ticks=6,unattributed_ticks=4')
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_token_mismatch(self):
        self.change('id=23,crc=','id=24,crc=')
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_wrong_profile_scope(self):
        self.change('act=swiglu_plus_both_residuals','act=swiglu_only')
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_wrong_prompt_binding(self):
        self.exp['results'][0]['ids'][0]=4;self.save()
        with self.assertRaises(ValueError):self.run_verify()
    def test_rejects_wrong_stage_token_count(self):
        self.change('E2E_STAGES,p=0,scope=prefill,tokens=127','E2E_STAGES,p=0,scope=prefill,tokens=126')
        with self.assertRaises(ValueError):self.run_verify()

if __name__=='__main__':unittest.main()
