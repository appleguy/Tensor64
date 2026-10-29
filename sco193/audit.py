"""SCO-194: stdlib ANALYTIC arithmetic only; no model imports or execution.

Run using the task's t64-predictor-fitter interpreter. Outputs are UNCLEAN.
Q6 means the fixed-point activation/output kernel, NOT six-bit weights.
"""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
CFG = SOURCE / 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json'
cfg = json.loads(CFG.read_text())
assert hashlib.sha256(CFG.read_bytes()).hexdigest() == 'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'
assert (cfg['n_groups'], cfg['n_physical_layers'], cfg['loops'], cfg['num_experts'], cfg['top_k']) == (5, 2, 2, 10, 1)
assert cfg['kv_share_loops'] and cfg['engram_v2'] and not cfg['use_engram']

def packed(p):
    assert p % 512 == 0
    return p // 2 + 2 * (p // 512)

D, F, X, V, R = 512, 704, 640, 16384, 128
CORE = 10 * packed(2*D*D + 2*D*128 + 3*D*F)
BANK = packed(3*D*X)
HEAD = packed(R*(D+V))
PROJ = packed(2*512*512)
assert (CORE, BANK, HEAD, PROJ) == (8751360, 495360, 1089792, 264192)
# Matrix coefficients actually applied per position through all twenty depths.
# First-loop K/V reused in loop two. Engram occurs once, router once/bank.
MAC = {
    'q_o': 20*2*D*D,
    'k_v': 10*2*D*128,
    'shared_ffn': 20*3*D*F,
    'selected_expert': 20*3*D*X,
    'head': R*(D+V),
    'engram_projections': 2*512*512,
    'routers': 10*D*10,
}
MATRIX_MACS = sum(MAC.values())
ATTENTION_MACS = 20*2*D*256
TICKS = {1:12474.0, 2:20859.5, 4:38007.5, 8:72560.0}
HZ = 46875000
RATES = {'stock':5270000, 'geometry':14800000, 'fast':19460000}

def union(b, mode):
    return {'same':1., 'uniform':10*(1-.9**b), 'distinct':float(b)}[mode]

def traffic(b, mode='uniform', expert_reads=2, core_reads=1):
    # Group-local loops retain the two core blocks; a single expert slab reloads
    # banks on loop two. expert_reads=1 is the all-union-resident lower bound.
    u=union(b, mode)
    return {'trunk':CORE*core_reads, 'experts':10*BANK*u*expert_reads,
            'head':HEAD, 'input':272*b,
            'engram_useful_sd':272*b, 'engram_sector_sd':4096*b,
            'engram_bridge_pi':4096*b, 'engram_projection_pi':0}

def pass_cost(b, rate, mode='uniform', expert_reads=2, core_reads=1):
    w=traffic(b, mode, expert_reads, core_reads)
    pi=sum(w[k] for k in ['trunk','experts','head','input','engram_bridge_pi'])/rate
    # Homogeneous equivalent-tile EXTRAPOLATION, not Tick or calibrated time.
    rsp=MATRIX_MACS/(32*512)*TICKS[b]/HZ
    return {'pi_s':pi, 'rsp_equivalent_s':rsp,
            'resource_floor_s':max(pi,rsp), 'serial_resource_sum_s':pi+rsp}

def memory(b,s,j):
    # Simultaneous conservative reservations, no reuse of listed workspaces.
    a={'hidden_residual_norm_q_early':5*D*b*2, 'layer_kv_fp16':2*128*b*2,
       'shared_gate_up_product':3*F*b*2, 'expert_gate_up_product':3*X*b*2,
       'engram_mem_k_v':3*512*b*2, 'rank_hidden':R*b*2,
       'online_attention_stats':3*8*b*4, 'logit_chunk_fp32':32*b*4}
    extra={'routes_and_gates':60*b, 'token_candidate_confidence':8*b,
           'engram_addresses':32*b, 'mask_bitsets':2*math.ceil(b/8),
           'pass_schedule':8*(s+j)+64, 'mask_and_denoise_embeddings':1024*(s+1)}
    fixed={'two_core_slabs':2*875136, 'one_expert_slab':BANK,
           'head_stream_slab':8256, 'engram_projections':PROJ,
           'kv256_int8_codes_fp32_scales':256*10*272,
           'unexported_fp16_assumption':148480, 'sd_sector_slab':512,
           'input_row_slab':272}
    shadow=b*10*272 if j else 0
    return {'activations':a,'extra':extra,'fixed_named':fixed,
            'clean_block_kv_shadow':shadow,
            'named_sum':sum(a.values())+sum(extra.values())+sum(fixed.values())+shadow,
            'strict_room_before_runtime':7597480-(sum(a.values())+sum(extra.values())+sum(fixed.values())+shadow),
            'dmem_allocated':4096,'dmem_active_payload_plus_queue':1792+288*b,
            'complete_peak_bytes':None}

rows=[]
for mode in ['same','uniform','distinct']:
 for reloads in [1,2]:
  for b in [2,4,8]:
   for s in [1,2,4,8]:
    for j in [0,1]:
     w=traffic(b,mode,reloads)
     for rung,rate in RATES.items():
      ar=pass_cost(1,rate,'same',reloads)
      c=pass_cost(b,rate,mode,reloads)
      g=c['resource_floor_s']/ar['resource_floor_s']
      row={'label':'ANALYTIC / EXTRAPOLATED / UNCLEAN', 'union_mode':mode,
           'expert_loop_reads':reloads,'b':b,'s':s,'clean_passes':j,'rung':rung,
           'union_per_bank':union(b,mode),'passes':s+j,
           'trunk_B':(s+j)*w['trunk'],'expert_B':(s+j)*w['experts'],
           'head_B':(s+j)*w['head'],'input_B':(s+j)*w['input'],
           'engram_useful_sd_B':(s+j)*w['engram_useful_sd'],
           'engram_sector_sd_B':(s+j)*w['engram_sector_sd'],
           'engram_bridge_pi_B':(s+j)*w['engram_bridge_pi'],
           'g_min_plain_AR':g,'g_min_if_best_AR_1p25x':1.25*g,
           'g_min_if_best_AR_2x':2*g,'g_max':b/(s+j),
           'commits_min_plain_AR':(s+j)*g,
           'commits_min_if_best_AR_1p25x':(s+j)*1.25*g,
           'commits_min_if_best_AR_2x':(s+j)*2*g,
           'pi_only_g_min':c['pi_s']/ar['pi_s'],
           'sum_model_g_min':c['serial_resource_sum_s']/ar['serial_resource_sum_s'],
           'ar_resource_floor_s':ar['resource_floor_s'],**c}
      rows.append(row)

# Concrete speculative-control sensitivities; m counts all target input rows,
# proposals=m-1 including a paid bonus/correction row. d is extra draft time.
controls=[]
for rung,rate in RATES.items():
 for m in [2,4,8]:
  for p in [.0,.5,.8,1.]:
   for draft_s in [0.,.02]:
    a=sum(p**i for i in range(m))
    t=pass_cost(m,rate)['resource_floor_s']+draft_s
    t1=pass_cost(1,rate,'same')['resource_floor_s']
    controls.append({'label':'ANALYTIC ASSUMPTION / UNCLEAN','rung':rung,'target_rows':m,
                     'iid_conditional_p':p,'extra_draft_s':draft_s,'assumed_commits':a,
                     'control_s_per_commit':t/a,'best_control_speedup_eta':max(1.,t1/(t/a))})

out={'label':'ANALYTIC / UNCLEAN; equivalent-tile extrapolation, not SIM-TICK',
     'matrix_macs':MAC,'matrix_macs_total':MATRIX_MACS,
     'attention_qk_av_macs_per_position_ctx256':ATTENTION_MACS,
     'q6_count_medians_PHYS_diagnostic':TICKS,'nominal_count_hz_uncalibrated':HZ,
     'rates_PHYS_reported_rounded_Bps':RATES,'rows':rows,'ar_controls_assumed':controls,
     'memory':[{'b':b,'s':s,'j':j,**memory(b,s,j)} for b in [2,4,8] for s in [1,2,4,8] for j in [0,1]]}
(ROOT/'accounting.json').write_text(json.dumps(out,indent=2)+'\n')
with (ROOT/'break_even.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
assert len(rows)==432
assert abs(union(8,'uniform')-5.6953279)<1e-8
assert all(r['g_max']<=r['b'] for r in rows)
assert all(r['commits_min_plain_AR']==r['passes']*r['g_min_plain_AR'] for r in rows)
assert memory(8,1,1)['dmem_active_payload_plus_queue']==4096
assert sum(memory(1,1,1)['activations'].values())==17248
# Regression counterexample: lower-bound retention must not masquerade as one
# buffer's actual traffic; 1.276 is deliberately absent from the model inputs.
assert traffic(8,'uniform',2)['experts']==2*traffic(8,'uniform',1)['experts']
print(json.dumps({'rows':len(rows),'matrix_macs':MATRIX_MACS,'scalar_rsp_equivalent_s':pass_cost(1,19460000)['rsp_equivalent_s'], 'checks':'PASS'},indent=2))
