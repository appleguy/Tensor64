"""Derive an interactive guest from a validated synthetic physical G3 build.

Does not upload. The resulting ROM must independently pass alias/cart, memory,
SD-bank verification, and physical tests; copying assets is not a proof.
"""
import argparse, hashlib, json, os, shutil, struct, subprocess, sys
from pathlib import Path
from stage_visitor_guest import stage as stage_guest
from stage_visitor_shell import stage_demo
from stage_visitor_ui import stage_ui
from stage_visitor_tokenizer import stage as stage_tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts import build_w7_overlap_v1 as w7, x5v6_moe as moe
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SHELL=ROOT/'benchmarks/n64/convention_demo_v1'

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def compact_group_gap(blob, count, width, remove):
    """Remove only unused padding between the two layer pools; preserve records."""
    layers=moe.validate_group(blob,count,width)
    start=layers[0]['expert_off']+count*layers[0]['expert_bytes']
    end=layers[1]['shared_off']
    if remove < 0 or remove % 64 or remove > end-start or any(blob[start:start+remove]):
        raise ValueError('invalid or nonzero MoE gap compaction')
    out=bytearray(blob[:start]+blob[start+remove:])
    struct.pack_into('>I',out,32,layers[1]['shared_off']-remove)
    struct.pack_into('>I',out,40,layers[1]['expert_off']-remove)
    moe.validate_group(out,count,width)
    return bytes(out)

def compact_visitor_telemetry(source):
    """Bound the visitor text log; SRAM crash capsule and checkpoints stay intact."""
    changes = (
        ('#define HW_LOG_BYTES 32768u', '#define HW_LOG_BYTES 4096u'),
        ('#define HW_PAYLOAD_CAP (T64_HW_PAYLOAD_END - HW_HEADER_BYTES)',
         '#define HW_PAYLOAD_CAP (HW_LOG_BYTES - HW_HEADER_BYTES)'),
        ("""    if (hw_log_truncated || hw_log_len > HW_PAYLOAD_CAP - truncated_bytes) {
        hw_log_truncated = true;
        return;
    }""", """    if (hw_log_truncated || hw_log_len > HW_PAYLOAD_CAP - truncated_bytes) {
        /* The saved log is explicitly incomplete, but never hide a later fault. */
        char line[256];
        va_list ap;
        va_start(ap, fmt);
        int n = vsnprintf(line, sizeof(line), fmt, ap);
        va_end(ap);
        if (n >= 0 && (!strncmp(line, "ERROR,", 6) || !strncmp(line, "STATUS,", 7)))
            debugf("%s", line);
        hw_log_truncated = true;
        return;
    }"""),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError('telemetry source drift: ' + old[:64])
        source = source.replace(old, new)
    return source

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path); p.add_argument('out',type=Path); p.add_argument('--text-pad',type=int,default=8192)
    p.add_argument('--tokenizer',type=Path,required=True); p.add_argument('--tokenizer-sha256',required=True)
    p.add_argument('--id-map',type=Path,required=True); p.add_argument('--id-map-sha256',required=True)
    p.add_argument('--validate-128',action='store_true',help='diagnostic 128 outputs with logits CRC')
    token_mode=p.add_mutually_exclusive_group()
    token_mode.add_argument('--cart-tokenizer',dest='cart_tokenizer',action='store_true',help='use cart-resident tokenizer (default)')
    token_mode.add_argument('--rdram-tokenizer',dest='cart_tokenizer',action='store_false',help='legacy RDRAM tokenizer for comparisons')
    p.set_defaults(cart_tokenizer=True)
    p.add_argument('--cart-tokenizer-trace',action='store_true',help='log raw pieces, token IDs and PI timings')
    p.add_argument('--diagnostic-telemetry',action='store_true',help='retain full benchmark text log')
    p.add_argument('--compact-group4-gap',type=int,default=0,metavar='BYTES')
    p.add_argument('--superbpe-heap', action='store_true', help='experimental indexed SuperBPE merge heap')
    p.add_argument('--stack-paint',action='store_true',help='instrument the visitor stack write watermark')
    a=p.parse_args(); base=a.base.resolve(); out=a.out.resolve()
    if a.cart_tokenizer_trace and not a.cart_tokenizer: raise ValueError('cart trace requires --cart-tokenizer')
    if out.exists(): raise ValueError('output must not already exist')
    meta=json.loads((base/'manifest.json').read_text())
    if (meta['context_tokens']!=256 or meta['vocab_size']!=16384 or
        meta['g3_runtime']['sampler']!='t75-q6-rep13-full-history-v1' or
        not meta['g3_runtime']['trained_format_router'] or not meta['pi_fast']):
        raise ValueError('base is not the validated ctx256 T75 trained-format path')
    if digest(base/meta['rom_file'])!=meta['rom_sha256'] or digest(base/meta['elf_file'])!=meta['elf_sha256']:
        raise ValueError('base build identity mismatch')
    source_fs=base/'build/obj/fsroot'
    for name in meta['asset_layout']:
        expected=meta['source_hashes'].get('g3_asset:'+name,meta['source_hashes'].get('asset:'+name))
        if not expected or digest(source_fs/name)!=expected:
            raise ValueError('base asset SHA mismatch: '+name)
    out.mkdir(parents=True); shutil.copytree(base/'source',out/'source')
    fs=out/'build/obj/fsroot'; fs.parent.mkdir(parents=True); shutil.copytree(source_fs,fs)
    if a.compact_group4_gap:
        path=fs/'x5v6_core_4.bin'
        path.write_bytes(compact_group_gap(path.read_bytes(),meta['moe_e'],meta['moe_expert'],a.compact_group4_gap))
    telemetry=out/'source/benchmarks/n64/hardware_telemetry.c'
    if not a.diagnostic_telemetry:
        telemetry.write_text(compact_visitor_telemetry(telemetry.read_text()))
    c=out/'source/benchmarks/n64/e2e_decoder_v1'
    (c/'main.c').write_text(stage_guest((c/'main.c').read_text(),(HERE/'visitor_guest_driver.inc').read_text()))
    for name in ('visitor_backend.c','visitor_backend.h','visitor_template.c','visitor_template.h',
                 'visitor_demo_bridge.c','visitor_demo_bridge.h','visitor_keyboard.c','visitor_keyboard.h','visitor_tokenizer.h'):
        shutil.copyfile(HERE/name,c/name)
    for name in ('demo.h','tokenizer.h'): shutil.copyfile(SHELL/name,c/name)
    shutil.copyfile(HERE/'visitor_assets.h',c/'assets.h')
    ui = stage_ui((SHELL/'main.c').read_text())
    if a.stack_paint:
        shutil.copyfile(HERE/'visitor_stack_paint.h',c/'visitor_stack_paint.h')
        anchor='    debugf("VISITOR,READY,synthetic=1\\n");\n    for(;;) {'
        if ui.count(anchor)!=1: raise ValueError('visitor stack paint start drift')
        ui=ui.replace(anchor,'    if (!visitor_stack_paint()) { debugf("VISITOR,STACK_ERROR\\n"); return; }\n'+anchor,1)
        anchor='            debugf("VISITOR,DONE,reason=%s,tokens=%u,wall_ticks=%llu,ticks_per_sec=%u,rdram_highwater=%u\\n",'
        if ui.count(anchor)!=1: raise ValueError('visitor stack paint dump drift')
        ui=ui.replace(anchor,'            visitor_stack_paint_dump();\n'+anchor,1)
        ui=ui.replace('void visitor_ui_run(void) {','#include "visitor_stack_paint.h"\nvoid visitor_ui_run(void) {',1)
    (c/'visitor_ui.c').write_text(ui)
    (c/'demo.c').write_text(stage_demo((SHELL/'demo.c').read_text()))
    superbpe = stage_tokenizer(a.tokenizer,a.tokenizer_sha256,c,a.id_map,a.id_map_sha256,
                    fs/'visitor_tok.bin' if a.cart_tokenizer else None)
    if a.cart_tokenizer:
        for name in ('visitor_cart_pi.c','visitor_cart_encode.c','visitor_cart_encode.h',
                     'visitor_cart_reader.c','visitor_cart_reader.h'):
            shutil.copyfile(HERE/name,c/name)
    mk=c/'Makefile'; s=mk.read_text(); marker='$(BUILD_DIR)/e2e_decoder_v1.elf: $(OBJS)'
    names='visitor_ui demo visitor_backend visitor_template visitor_demo_bridge visitor_keyboard'.split()
    names += ['visitor_cart_pi','visitor_cart_encode','visitor_cart_reader'] if a.cart_tokenizer else ['visitor_tokenizer']
    extra=('CFLAGS += -DVISITOR_CART_TOKENIZER=1\nDFS_FILES += visitor_tok.bin\n' if a.cart_tokenizer else '')
    if a.superbpe_heap and not superbpe: raise ValueError('heap requires SuperBPE')
    if superbpe: extra+='CFLAGS += -DVISITOR_SUPERBPE=1\n'
    if a.superbpe_heap: extra+='CFLAGS += -DVISITOR_SUPERBPE_HEAP=1\n'
    if a.validate_128: extra+='CFLAGS += -DVISITOR_VALIDATE_128=1\n'
    if a.cart_tokenizer_trace: extra+='CFLAGS += -DVISITOR_CART_TRACE=1\n'
    extra+='OBJS += '+ ' '.join('$(BUILD_DIR)/'+n+'.o' for n in names)+'\n'
    for n in names:
        extra+=f'$(BUILD_DIR)/{n}.o: $(SOURCE_DIR)/{n}.c\n\t@mkdir -p $(dir $@)\n\t$(CC) $(CFLAGS) -c $< -o $@\n'
    if s.count(marker)!=1: raise ValueError('makefile drift')
    mk.write_text(s.replace(marker,extra+marker))
    cmd=list(meta['build_command']); cmd[cmd.index('-f')+1]=str(c/'Makefile')
    cmd=[('PROJECT_ROOT='+str(out/'source')) if x.startswith('PROJECT_ROOT=') else ('X5V6_TEXT_PAD='+str(a.text_pad)) if x.startswith('X5V6_TEXT_PAD=') else 'ROM_BUILD_ID=t64rom1:g3-visitor-demo-synthetic-v1' if x.startswith('ROM_BUILD_ID=') else x for x in cmd]
    env=dict(os.environ,N64_INST=meta['toolchain']['prefix'])
    env['PATH']=str(Path(env['N64_INST'])/'bin')+os.pathsep+env.get('PATH','')
    subprocess.run(cmd,cwd=out/'build',env=env,check=True)
    rom=out/'build/e2e_decoder_v1.z64'; elf=out/'build/obj/e2e_decoder_v1.elf'
    subprocess.run([sys.executable,str(ROOT/'benchmarks/n64/patch_telemetry_rom_header.py'),str(rom)],check=True)
    image=bytearray(rom.read_bytes()); image[:4]=bytes.fromhex('801f0705'); rom.write_bytes(image)
    if len(image)>=0x3fe0000 or image[0x3b:0x3e]!=b'NZL': raise ValueError('ROM header/size')
    pairs=['attention:lrintf','t64_quantize_act:lrintf','t64_norm_quant:lrintf','t64_kv_store:lrintf',
           'g3_trained_route.constprop.0:lrintf','g3_trained_route.constprop.0:sqrtf','e_expf:lrintf']
    alias=subprocess.run([sys.executable,str(ROOT/'scripts/check_icache_alias.py'),'--elf',str(elf),
                          '--nm',str(Path(env['N64_INST'])/'bin/mips64-elf-nm'),
                          *[arg for pair in pairs for arg in ('--pair',pair)]],capture_output=True,text=True)
    (out/'icache_alias_check.txt').write_text(alias.stdout+alias.stderr)
    if alias.returncode: raise ValueError('I-cache alias gate failed')
    files={x.name:x.read_bytes() for x in fs.iterdir() if x.is_file()}
    layout=w7.find_asset_layout(bytes(image),files)
    reads={f'x5v6_core_{g}.bin':moe.read_ranges(files[f'x5v6_core_{g}.bin'],meta['moe_e'],meta['moe_expert']) for g in range(meta['groups'])}
    bad=moe.cart_window_violations(layout,reads)
    for name in ('g3_rows.bin','z3_head.bin','g3_router.bin') + (('visitor_tok.bin',) if a.cart_tokenizer else ()):
        start=layout[name]['rom_offset']; end=start+layout[name]['bytes']
        if start<0x3900000 and end>0x3800000 or end>0x3fe0000: bad.append(name)
    if bad: raise ValueError('cart window gate failed: '+str(bad))
    (out/'build_identity.json').write_text(json.dumps({'rom_sha256':digest(rom),'elf_sha256':digest(elf),
        'base_rom_sha256':meta['rom_sha256'],'tokenizer_sha256':a.tokenizer_sha256,
        'id_map_sha256':a.id_map_sha256,'text_pad':a.text_pad,'group4_gap_removed':a.compact_group4_gap,
        'cart_tokenizer':a.cart_tokenizer,'cart_tokenizer_trace':a.cart_tokenizer_trace,'validate_128':a.validate_128,
        'cart_tokenizer_sha256':digest(fs/'visitor_tok.bin') if a.cart_tokenizer else None,
        'telemetry_log_bytes':32768 if a.diagnostic_telemetry else 4096,
        'moe_shared':meta['moe_shared'],'moe_expert':meta['moe_expert'],'cart_layout':layout,
        'stack_paint':a.stack_paint, 'superbpe_heap':a.superbpe_heap, 'label':'synthetic untrained; physical fit not established'},indent=2)+'\n')
    print('STAGED: alias/cart passed; physical fit and live behavior not established', flush=True)
    print('ROM',rom,digest(rom),flush=True)
if __name__=='__main__': main()
