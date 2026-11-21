import json,sys
import tick_falcon as T
CEIL=59408640
def plan_of(types, bands=None):
    p={'default':'w5s_g32'}; p.update(types)
    for (rng,f) in (bands or []):
        for li in rng:
            for n,_,_ in T.MATS: p[f'{li}.{n}']=f
    return p
M={
 'mixA':(plan_of({'q_proj':'w4s_g32','k_proj':'w4s_g32','o_proj':'w4s_g32','gate_proj':'w4s_g32','in_proj':'w4s_g32','up_proj':'w4s_g32','v_proj':'w6s_g32','down_proj':'w6s_g32','out_proj':'w6s_g32'}),'w5s_g32'),
 'mixB':(plan_of({'q_proj':'w4s_g32','k_proj':'w4s_g32','o_proj':'w4s_g32','gate_proj':'w4s_g32','in_proj':'w4s_g32','out_proj':'w6s_g32','down_proj':'w6s_g32'}, [(range(0,4),'w6s_g32')]),'w5s_g32'),
 'mixC':(plan_of({'q_proj':'w5s_g32','k_proj':'w5s_g32','o_proj':'w5s_g32','gate_proj':'w5s_g32','in_proj':'w5s_g32','up_proj':'w5s_g32','v_proj':'w6s_g32','out_proj':'w8_g32','down_proj':'w8_g32'}),'w6s_g32'),
 'mixD':(plan_of({'q_proj':'w4s_g32','k_proj':'w4s_g32','o_proj':'w4s_g32','gate_proj':'w4s_g32','in_proj':'w5s_g32','up_proj':'w5s_g32','v_proj':'w6s_g32','out_proj':'w6s_g32','down_proj':'w6s_g32'}),'w4s_g32'),
 'w5s':({'default':'w5s_g32'},'w5s_g32'),'w4s':({'default':'w4s_g32'},'w4s_g32'),
}
if __name__=='__main__':
    for n,(p,h) in M.items():
        tp={k if '.' not in k else (int(k.split('.')[0]),k.split('.')[1]):v for k,v in p.items()}
        r=T.plan_cost(tp,head=h,kv='fp16')
        print(n,r['bytes'],round(r['bpw'],3),r['bytes']<=CEIL,r['token_ms'],r['bound'])
