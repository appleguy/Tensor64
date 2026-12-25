import sys, re, random
from collections import Counter
sys.path.insert(0,'/private/var/folders/kk/8f91x46n0_76hss0y8pjfv7m0000gn/T/opencode')
sys.path.insert(0,'/Volumes/sNVM/workspaces/Tensor64/repo/experiments/neural_life')
import sim_apply_asm as S, gen_apply_sparse2 as G
elf=sys.argv[1]
img=S.ELFImage(elf); insns=S.parse_dis(elf)
start=img.symbol('life_apply_sparse2_batch')[0]
w2=G.parse_w2(); thresholds=G.find_thresholds()
th=[int(x) for x in re.findall(r'-?\d+',re.search(r'life_relu_threshold\[LIFE_H\]\s*=\s*\{([^}]*)\}',(G.HERE/'life_apply_thresh.h').read_text(),re.S).group(1))]
def run(active_frac=0.57, miss_cost=0, seed=42):
    mem=S.Memory()
    for base,blob in img.mem_ranges: mem.add_image(base,blob)
    hb_addr=0x80050220; src_addr=0x8016ff50; dst_addr=0x80178f50
    drv_addr=0x8007d730; light_addr=0x8007d330; act_addr=0x80177f50
    rng=random.Random(seed); n=256
    for k in range(n):
        row=[0]*40
        for h in range(40):
            if rng.random()<active_frac:
                # comfortably above threshold (acc ~ large positive)
                acc=th[h]+rng.randint(1000,200000)
            else:
                acc=th[h]-rng.randint(1,200000)
            acc=max(-0x80000000,min(0x7fffffff,acc))
            row[h]=acc & 0xffffffff
        for j,v in enumerate(row): mem.write_u32(hb_addr+k*160+j*4,v)
        for c in range(8):
            mem.write_u32(src_addr+k*128+c*4,S.bits_from_f32(S.f32(rng.uniform(-0.1,1.3))))
            mem.write_u32(dst_addr+k*128+c*4,S.bits_from_f32(S.f32(rng.uniform(-0.1,1.3))))
    for i in range(1024):
        mem.write_u8(drv_addr+i,0xaa); mem.write_u8(light_addr+i,0xaa); mem.write_u32(act_addr+i*4,0xdeadbeef)
    mixb=0x3c23d70a; keepb=S.bits_from_f32(S.f32(1.0-S.f32_from_bits(mixb)))
    return S.run_batch(insns,mem,start,0,hb=hb_addr,src=src_addr,dst=dst_addr,drv=drv_addr,light=light_addr,act=act_addr,params_addr=0x802f0000,sp=0x802f1000,mix_bits=mixb,keep_bits=keepb,n_cells=n,miss_cost=miss_cost)
for mc in (0,30,60):
    total,misses,fills,stalls,counts,ex,cache=run(active_frac=0.57,miss_cost=mc)
    print(f'miss_cost={mc} total_cyc={total} cyc/cell={total/256:.1f} misses={misses} stalls={dict(stalls)} exec={ex}')
    print('  fills',dict(fills))
    if mc==0:
        print('  region_c',dict(cache.region_cyc))
        print('  region_st',dict(cache.region_st))
        print('  top counts',counts.most_common(16))
