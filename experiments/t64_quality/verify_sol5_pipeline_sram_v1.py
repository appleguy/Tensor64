"""SOL5 full-context/profile checks layered on the existing E2E strict verifier."""
from __future__ import annotations
import hashlib,json,struct
from pathlib import Path
from experiments.t64_quality.e2e_decoder_v1.verify_e2e_physical_sram_v1 import verify as base_verify
from scripts.verify_grouped_stream_physical import attributes,read_crc_checked_payload

def verify(sram:Path,rom:Path,manifest:Path,elf:Path,expected:Path)->dict:
    meta=json.loads(manifest.read_text());exp=json.loads(expected.read_text())
    rom_data=rom.read_bytes()
    if len(rom_data)!=meta['rom_bytes'] or rom_data[:4]!=bytes.fromhex('801f0705') or rom_data[0x3b:0x3e]!=b'NZL':raise ValueError('ROM header/size')
    if meta.get('physical_upload_performed') is not False or meta.get('physical_measurement_taken') is not False:raise ValueError('build manifest scope')
    if meta.get('harness')!='sol5_full_context_v1' or meta.get('full_context')!=128:raise ValueError('SOL5 scope')
    if meta['gen_tokens']!=1 or any(len(p['ids'])!=128 for p in exp['results']):raise ValueError('not full context')
    pbin=b'T64PRM01'+struct.pack('>II',len(exp['results']),1)
    for p in exp['results']:pbin+=struct.pack('>I',128)+b''.join(struct.pack('>H',x) for x in p['ids'])
    if hashlib.sha256(pbin).hexdigest()!=meta['prompts_sha256']:raise ValueError('oracle prompt identity')
    oracle_sha=hashlib.sha256(expected.read_bytes()).hexdigest()
    if meta.get('expected_sha256')!=oracle_sha or meta['source_sha256'].get('expected.json')!=oracle_sha:raise ValueError('CPU oracle digest/ROM binding')
    fp=hashlib.sha256(json.dumps(meta['source_sha256'],sort_keys=True).encode()).hexdigest()
    if fp!=meta['source_fingerprint'] or meta['rom_build_id']!='t64rom1:e2e'+fp[:20]:raise ValueError('source identity')
    # The sim_e2e_v1 source-fingerprint gate (f99d23b) covers simulator-made fixtures (no 'oracle' key). SOL5 builder fixtures
    # come from a C CPU oracle; their bytes are already bound above (expected_sha256 -> source fingerprint -> build id).
    c_oracle='CPU' in exp.get('oracle','') and 'sim_source_sha256' not in exp
    report=base_verify(sram,rom,manifest,elf,expected,allow_legacy_fixture=c_oracle)
    if c_oracle:report['fixture_source']='C CPU oracle bound by expected_sha256; sim_e2e fingerprint not applicable'
    if report['status']!='accepted_bit_exact':raise ValueError('SOL5 token/logit parity failed')
    text,_=read_crc_checked_payload(sram.read_bytes());rows=text.splitlines()
    if meta.get('video_heartbeat_hz')==1:
        video=[attributes(x,'T64BENCH,SOL5_VIDEO,') for x in rows if x.startswith('T64BENCH,SOL5_VIDEO,')]
        if len(video)!=1 or any(video[0].get(k)!=v for k,v in {'hz':'1','width':'256','height':'240','framebuffer_bytes':'122880'}.items()) or int(video[0].get('beats','0'))<1 or int(video[0].get('irq_ticks','0'))<=0:raise ValueError('video heartbeat evidence')
        report['video']=video[0]
    contracts=[attributes(x,'T64BENCH,SOL5_CONTRACT,') for x in rows if x.startswith('T64BENCH,SOL5_CONTRACT,')]
    act_contract='swiglu_plus_both_residuals_and_ffn_quant' if meta.get('swiglu_execution')=='integer_bfp24_quant_one_fence' else 'swiglu_plus_both_residuals'
    if contracts!=[{'norm':'fused_rmsnorm_quant','quant':'standalone_only','profile':'complete_fused_call','context':'128',
                   'embed':'token_plus_step','act':act_contract}] or meta['profile_contract'].get('act')!=act_contract:raise ValueError('profile contract')
    toks=[attributes(x,'T64BENCH,E2E_TOK,') for x in rows if x.startswith('T64BENCH,E2E_TOK,')]
    for t in toks:
        if int(t['ctx'])!=128 or (int(t['end'])-int(t['start']))&0xffffffff!=int(t['ticks']):raise ValueError('token timing/context')
    accounts=[attributes(x,'T64BENCH,SOL5_ACCOUNT,') for x in rows if x.startswith('T64BENCH,SOL5_ACCOUNT,')]
    if len(accounts)!=meta['n_prompts']*2:raise ValueError('accounting count')
    seen=set()
    for a in accounts:
        key=(int(a['p']),a['scope'])
        if key in seen or key[0]>=meta['n_prompts'] or key[1] not in ['prefill','decode']:raise ValueError('accounting duplicate/scope')
        seen.add(key)
        stages=[attributes(x,'T64BENCH,E2E_STAGES,') for x in rows if x.startswith('T64BENCH,E2E_STAGES,') and f'p={key[0]},scope={key[1]},' in x]
        if len(stages)!=1:raise ValueError('missing stages')
        st=stages[0];stage_sum=sum(int(v) for k,v in st.items() if k not in ['p','scope','tokens'])
        total=int(a['total_ticks']);reported=report['prompts'][key[0]][key[1]+'_ticks']
        if total!=reported or stage_sum!=int(a['stage_ticks']) or total<stage_sum or total-stage_sum!=int(a['unattributed_ticks']):raise ValueError('accounting arithmetic')
        if int(a['tokens'])!=(127 if key[1]=='prefill' else 1) or int(st['tokens'])!=int(a['tokens']):raise ValueError('accounting token count')
    if meta.get('batch_linears',False):
        canary=[attributes(x,'T64BENCH,SOL5_BATCH_CANARY,') for x in rows if x.startswith('T64BENCH,SOL5_BATCH_CANARY,')]
        if canary!=[{'passed':'1','contract':'qkv_gate_up_v1'}]:raise ValueError('batched-linear canary')
        report['batch_linears']='QKV_loop0_and_gate_up_single_fence'
    if meta.get('norm_contract','SOL4_FP32')=='q14_bfp_v1':
        canary=[attributes(x,'T64BENCH,SOL5_NORM_CANARY,') for x in rows if x.startswith('T64BENCH,SOL5_NORM_CANARY,')]
        if canary!=[{'passed':'1','contract':'q14_bfp_v1','bound_local_relative_l1':'0.006'}]:raise ValueError('fixed-norm canary')
        if exp.get('norm_contract')!='q14_bfp_v1':raise ValueError('fixed-norm oracle contract')
        report['norm_contract']='q14_bfp_v1; exact changed-contract CPU oracle, host local restored-vector relative-L1 gate 0.006'
    elif meta.get('norm_contract','SOL4_FP32')!='SOL4_FP32':raise ValueError('unknown norm contract')
    if meta.get('rope_contract','SOL4_FP32')=='q14_q15_v1':
        canary=[attributes(x,'T64BENCH,SOL5_ROPE_CANARY,') for x in rows if x.startswith('T64BENCH,SOL5_ROPE_CANARY,')]
        if canary!=[{'passed':'1','contract':'q14_q15_v1','bound_local_relative_l1':'0.006','invalid_rejected':'1'}]:raise ValueError('fixed-RoPE canary/rejection')
        if exp.get('rope_contract')!='q14_q15_v1':raise ValueError('fixed-RoPE oracle contract')
        report['rope_contract']='q14_q15_v1; exact changed-contract CPU oracle, host local restored-vector relative-L1 gate 0.006'
    elif meta.get('rope_contract','SOL4_FP32')!='SOL4_FP32':raise ValueError('unknown RoPE contract')
    if meta.get('swiglu_execution') not in [None,'prepared_cpu','direct_fp32_rsp','integer_bfp24_quant_one_fence']:raise ValueError('unknown SwiGLU execution contract')
    if meta.get('swiglu_execution') in ['direct_fp32_rsp','integer_bfp24_quant_one_fence'] and meta.get('swiglu_contract')!='prepared_q14_bf32_v2':raise ValueError('direct SwiGLU numerical contract')
    if meta.get('swiglu_contract','SOL4_FP32')=='prepared_q14_bf32_v2':
        canary=[attributes(x,'T64BENCH,SOL5_SWIGLU_CANARY,') for x in rows if x.startswith('T64BENCH,SOL5_SWIGLU_CANARY,')]
        if canary!=[{'passed':'1','contract':'prepared_q14_bf32_v2','bound_local_relative_l1':'0.006','tail_guards':'1'}]:raise ValueError('fixed-SwiGLU canary/guards')
        report['swiglu_contract']='prepared_q14_bf32_v2; exact changed-contract CPU oracle, host local relative-L1 gate 0.006; CPU preparation/reconstruction timed'
        if meta.get('swiglu_execution') in ['direct_fp32_rsp','integer_bfp24_quant_one_fence']:
            direct=[attributes(x,'T64BENCH,SOL5_SWIGLU_DIRECT_CANARY,') for x in rows if x.startswith('T64BENCH,SOL5_SWIGLU_DIRECT_CANARY,')]
            if direct!=[{'passed':'1','tail_guards':'1','invalid_rejected':'1'}]:raise ValueError('direct SwiGLU canary/rejection')
            report['swiglu_contract']='prepared_q14_bf32_v2; exact changed-contract CPU oracle; FP32 preparation/reconstruction on RSP'
        if meta.get('swiglu_execution')=='integer_bfp24_quant_one_fence':
            fusion=[attributes(x,'T64BENCH,SOL5_FUSION_CANARY,') for x in rows if x.startswith('T64BENCH,SOL5_FUSION_CANARY,')]
            if fusion!=[{'passed':'1','staging':'integer_bfp24','fences':'1','stage_bits':'1','tail_guards':'1','invalid_rejected':'1'}] or meta.get('quant_contract')!='q24_standalone_v1':raise ValueError('fused SwiGLU/quant canary/contract')
            report['swiglu_contract']='prepared_q14_bf32_v2 + q24_standalone_v1; integer BFP24 RDRAM staging, two overlays, one fence, down GEMV consumes codes directly; fused quant time included in act'
    elif meta.get('swiglu_contract','SOL4_FP32')!='SOL4_FP32':raise ValueError('unknown SwiGLU contract')
    if meta.get('quant_contract','SOL4_FP32')=='q24_standalone_v1':
        canary=[attributes(x,'T64BENCH,SOL5_QUANT_CANARY,') for x in rows if x.startswith('T64BENCH,SOL5_QUANT_CANARY,')]
        if canary!=[{'passed':'1','contract':'q24_standalone_v1','bound_local_relative_l1':'0.006','tail_guards':'1','invalid_rejected':'1'}]:raise ValueError('standalone quant canary/rejection')
        report['quant_contract']='q24_standalone_v1; exact changed-contract CPU oracle; all conversions/quotients/sums on RSP, scalar scale materialization on CPU'
    elif meta.get('quant_contract','SOL4_FP32')!='SOL4_FP32':raise ValueError('unknown quant contract')
    precision_keys=['norm_contract','softmax_contract','rope_contract','swiglu_contract','quant_contract']
    if any(exp.get(k,'SOL4_FP32')!=meta.get(k,'SOL4_FP32') for k in precision_keys):raise ValueError('CPU oracle precision contract differs')
    if all(meta.get(k,'SOL4_FP32')=='SOL4_FP32' for k in precision_keys) and exp.get('oracle')!='unmodified_committed_SOL4_C_CPU_backend':raise ValueError('baseline oracle contract')
    if meta.get('softmax_contract','SOL4_FP32')=='q8_bf_v1':
        canary=[attributes(x,'T64BENCH,SOL5_SOFTMAX_CANARY,') for x in rows if x.startswith('T64BENCH,SOL5_SOFTMAX_CANARY,')]
        if canary!=[{'passed':'1','contract':'q8_bf_v1','bound_local_relative_l1':'0.006'}]:raise ValueError('fixed-softmax canary')
        if exp.get('oracle')!='SOL5_fixed_softmax_contract_CPU_with_local_relative_L1_gate_0.006':raise ValueError('fixed-softmax oracle contract')
        report['softmax_contract']='q8_bf_v1; exact changed-contract CPU oracle, host local coefficient relative-L1 gate 0.006'
    elif meta.get('softmax_contract','SOL4_FP32')!='SOL4_FP32':raise ValueError('unknown softmax contract')
    if report['aux_final']['ready']!='1':raise ValueError('AUX not ready')
    report['schema']='t64-sol5-full-context-physical-sram-v1'
    report['profile_contract']=meta['profile_contract'];report['accounting']=accounts
    report['full_context']=128
    return report
