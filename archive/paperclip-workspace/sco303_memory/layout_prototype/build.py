#!/usr/bin/env python3
"""Synthetic MIPS section layout; no executable decoder, ROM, or fit certification."""
import hashlib, json, os, re, subprocess
from pathlib import Path

D = Path(__file__).resolve().parent
ARCH = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json')
PIN = 'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'
TOOL = Path.home()/'.local/share/n64-toolchain/bin'
STRICT, ROM_CAP = 7597480, 66977792
# Separately reserved, deliberately no overlays. Sizes marked proxy unless explicitly shape-derived.
RAM = {'code':202*1024, 'data':163840, 'bss':64*1024, 'stack':128*1024,
       'heap':128*1024, 'framebuffer':150*1024, 'tokenizer':16*1024,
       'activations':123*1024, 'core_stream':2625408, 'expert_bank':495360,
       'kv_committed':348160, 'engram_work':189440, 'pi_input':512,
       'head_stream':65536, 'sd_stage':65536, 'journal_stage':21760,
       'journal_undo':21760, 'journal_metadata':8192, 'other_state':65536}
# Conditional 64,246,272-byte backing model; 1 MiB USB hole added to address extent.
ROM = {'embedding':4456448, 'head':1089792, 'weights_pre_usb':53174016,
       'weights_post_usb':5526016}
PHASES = ('fetch', 'compute', 'engram', 'head', 'commit', 'abort')
USE = {'fetch':['core_stream','expert_bank','pi_input'],
       'compute':['core_stream','expert_bank','kv_committed','activations'],
       'engram':['engram_work','sd_stage'], 'head':['head_stream'],
       'commit':['journal_stage','journal_undo','journal_metadata','kv_committed','other_state'],
       'abort':['journal_stage','journal_undo','journal_metadata','other_state']}
PERSISTENT = ['code','data','bss','stack','heap','framebuffer','tokenizer','kv_committed','other_state']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def run(*args): return subprocess.run(args, check=True, capture_output=True, text=True).stdout

def generate():
    if sha(ARCH) != PIN: raise ValueError('architecture hash mismatch')
    a=json.loads(ARCH.read_text())
    expected={'vocab_size':16384,'d_model':512,'n_groups':5,'n_physical_layers':2,'loops':2,'n_kv_heads':2,'head_dim':64,'head_rank':128,'head_tied_input':False,'kv_share_loops':True,'num_experts':10,'expert_ffn_hidden':640,'top_k':1}
    if any(a.get(k)!=v for k,v in expected.items()): raise ValueError('architecture mismatch')
    assembly=['.set noreorder', '.section .text,"ax",@progbits', '.globl _start', '_start:', '  nop']
    for n,size in RAM.items():
        assembly += [f'.section .mem_{n},"aw",@nobits', '.balign 16', f'.space {size}']
    for n,size in ROM.items():
        assembly += [f'.section .cart_{n},"a",@nobits', '.balign 16', f'.space {size}']
    (D/'layout.S').write_text('\n'.join(assembly)+'\n')
    ld=['OUTPUT_ARCH(mips)', 'ENTRY(_start)', 'SECTIONS {', ' . = 0x80000000;', ' .boot : { *(.text) }']
    for n in RAM: ld += [f' .mem_{n} (NOLOAD) : ALIGN(16) {{ *(.mem_{n}) }}']
    ld += [' . = 0x10000000;']
    for n in ('embedding','head','weights_pre_usb'): ld += [f' .cart_{n} (NOLOAD) : ALIGN(16) {{ *(.cart_{n}) }}']
    ld += [' . = 0x13900000;', ' .cart_weights_post_usb (NOLOAD) : ALIGN(16) { *(.cart_weights_post_usb) }', ' /DISCARD/ : { *(.reginfo) *(.MIPS.abiflags) *(.pdr) *(.gnu.attributes) *(.comment) }', '}']
    (D/'layout.ld').write_text('\n'.join(ld)+'\n')
    run(str(TOOL/'mips64-elf-gcc'),'-c','-mabi=32','-march=vr4300','-mno-abicalls','-fno-pic',str(D/'layout.S'),'-o',str(D/'layout.o'))
    run(str(TOOL/'mips64-elf-ld'),'-m','elf32ebmip','-T',str(D/'layout.ld'),'-Map',str(D/'layout.map'),'-o',str(D/'layout.elf'),str(D/'layout.o'))
    out=run(str(TOOL/'mips64-elf-readelf'),'-SW',str(D/'layout.elf'))
    (D/'sections.txt').write_text(out)
    sections={}
    for line in out.splitlines():
        m=re.match(r'\s*\[\s*\d+\]\s+(\.\S+)\s+\S+\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\S+\s+(\S+)',line)
        if m and 'A' in m[5] and int(m[4],16):
            sections[m[1]]={'address':int(m[2],16),'elf_file_offset':int(m[3],16),'size':int(m[4],16)}
    # Allocations are reserved for the full execution: phase use does not imply reuse.
    events={str(depth):[{'phase':p,'live':list(RAM), 'used':sorted(set(PERSISTENT+USE[p])), 'staged_steps':depth} for p in PHASES] for depth in (0,8)}
    receipt={'kind':'HOST synthetic MIPS linker sections; NOLOAD, not ROM image or runtime high-water',
      'architecture':{'path':str(ARCH),'sha256':sha(ARCH),'context_override':128,'expert_banks':1,'head':'streamed rank128'},
      'tools':{x:{'path':str(TOOL/x),'sha256':sha(TOOL/x)} for x in ('mips64-elf-gcc','mips64-elf-ld','mips64-elf-readelf')},
      'source_hashes':{p.name:sha(p) for p in (D/'build.py',D/'layout.S',D/'layout.ld',D/'layout.elf',D/'layout.map')},
      'journal_reference':{str(p):sha(p) for p in (D.parent.parent/'sco292_integration/state_journal/ring.py',D.parent.parent/'sco292_integration/state_journal/coordinator.py')},
      'sections':sections,'events':events,'rings':[{'layer':i,'kind':k,'bytes_per_row':136,'capacity':128,'max_staged':8} for i in range(10) for k in ('K','V')],
      'sd':{'modeled_image_with_prefix_bytes':433698816,'cap_bytes':536870912,'packing':'packed15 ANALYTIC placeholder, not built'},
      'rom':{'base':0x10000000,'usb_start':0x13800000,'usb_end':0x13900000,'save_reserved_bytes':131072,'image_save_cap':ROM_CAP},
      'coverage':{'linker_offsets':'MEASURED-HOST synthetic ELF only','sizes':'MODELED placeholders; no actual compiled decoder or target peak','runtime_allocations':'UNKNOWN','stack_heap_high_water':'UNKNOWN','trained_assets':'UNKNOWN','journal_complete_state':'UNKNOWN','rom_real_image':'UNKNOWN','aliasing':'none assumed'},
      'unclean_residuals':'178 train/4 validation legacy locked-evaluation hits unresolved; 297 train/2 selection lexical candidates excluded without independent disposition; semantic/near-duplicate/source-family and SFT all-turn scans incomplete; never train on or score lockbox'}
    receipt['checks']=validate(receipt)
    (D/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    return receipt

def validate(r):
    s=r['sections']; errors=[]
    def check(ok,msg):
        if not ok: errors.append(msg)
    required={'.mem_'+x for x in RAM}|{'.cart_'+x for x in ROM}|{'.boot'}
    check(set(s)==required,'missing or unexpected live section')
    for name,size in {**{'.mem_'+k:v for k,v in RAM.items()},**{'.cart_'+k:v for k,v in ROM.items()}}.items():
        check(name in s and s[name]['size']==size,'missing or incorrect '+name)
    check(len(r['rings'])==20 and {(x['layer'],x['kind']) for x in r['rings']}=={(i,k) for i in range(10) for k in ('K','V')},'incomplete rings')
    check(all(x['bytes_per_row']==136 and x['capacity']==128 and x['max_staged']==8 for x in r['rings']),'ring geometry mismatch')
    staged=sum(x['bytes_per_row'] for x in r['rings'])*8
    check(RAM['journal_stage']>=staged and RAM['journal_undo']>=staged,'journal insufficient')
    check(RAM['kv_committed']>=sum(x['bytes_per_row']*x['capacity'] for x in r['rings']),'committed KV insufficient')
    for depth in ('0','8'):
        ev=r['events'].get(depth,[])
        check([e['phase'] for e in ev]==list(PHASES),'missing phase '+depth)
        for e in ev:
            check(set(e['live'])==set(RAM) and set(e['used'])==set(PERSISTENT+USE[e['phase']]) and set(e['used'])<=set(e['live']) and e['staged_steps']==int(depth),'missing live allocation/event')
    check(r['sd']['modeled_image_with_prefix_bytes'] <= r['sd']['cap_bytes'] == 536870912, 'SD capacity exceeded')
    for prefix in ('.mem_', '.cart_'):
        spans=sorted((v['address'],v['address']+v['size'],k) for k,v in s.items() if k.startswith(prefix))
        if prefix=='.mem_' and '.boot' in s: spans.append((s['.boot']['address'],s['.boot']['address']+s['.boot']['size'],'.boot')); spans.sort()
        for x,y in zip(spans,spans[1:]): check(x[1]<=y[0],'unproven alias '+x[2]+' '+y[2])
    mem=[v for k,v in s.items() if k.startswith('.mem_') or k=='.boot']
    cart=[v for k,v in s.items() if k.startswith('.cart_')]
    if mem:
        ram_extent=max(x['address']+x['size'] for x in mem)-0x80000000
        check(ram_extent<=STRICT,'strict RAM exceeded')
    else: ram_extent=None; errors.append('missing RAM')
    if cart:
        extent=max(x['address']+x['size'] for x in cart)-r['rom']['base']
        check(all(x['address']>=r['rom']['base'] and (x['address']+x['size']<=r['rom']['usb_start'] or x['address']>=r['rom']['usb_end']) for x in cart),'USB overlap')
        check(extent+r['rom']['save_reserved_bytes']<=ROM_CAP,'ROM/save cap exceeded')
    else: extent=None; errors.append('missing ROM')
    return {'synthetic_layout_pass':not errors,'errors':errors,'ram_reserved_extent_bytes':ram_extent,'rom_address_extent_bytes':extent,'rom_plus_save_bytes':None if extent is None else extent+r['rom']['save_reserved_bytes'], 'deployment_fit':False,'deployment_fit_reason':'unknown actual runtime, journal state and built image; synthetic placeholders are not proof'}

if __name__=='__main__':
    x=generate(); print(json.dumps(x['checks'],indent=2))
