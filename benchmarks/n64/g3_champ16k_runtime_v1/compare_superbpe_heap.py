import ctypes as c, json, subprocess, tempfile
from pathlib import Path
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build
from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_reader import Cart, READ, HERE
from tokenizers import Tokenizer
p='/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v3/superbpe-16384/stage2/tokenizer.json'; blob=build(json.load(open(p))); t=Tokenizer.from_file(p)
with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
 for mode in ('baseline','heap'):
  enc=subprocess.check_output(['git','show','54db1a1c:benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c'],text=True) if mode=='baseline' else (HERE/'visitor_cart_encode.c').read_text()
  reader=(HERE/'visitor_cart_reader.c').read_text().replace('#include <string.h>','#include <string.h>\nunsigned pair_calls;').replace('    if (!c || !out || !rank || a>=c->count', '    pair_calls++;\n    if (!c || !out || !rank || a>=c->count')
  Path(d,'enc.c').write_text(enc); Path(d,'reader.c').write_text(reader)
  lib=Path(d,mode+'.dylib');subprocess.run(['cc','-O2',*(['-DVISITOR_SUPERBPE_HEAP'] if mode=='heap' else []),'-shared','-fPIC','-I',str(HERE),str(Path(d,'reader.c')),str(Path(d,'enc.c')),'-o',str(lib)],check=True)
  dll=c.CDLL(str(lib));dll.visitor_cart_init.argtypes=[c.POINTER(Cart),READ,c.c_void_p,c.c_uint32];dll.visitor_cart_encode_superbpe.argtypes=[c.POINTER(Cart),c.c_char_p,c.c_size_t,c.POINTER(c.c_uint32),c.c_uint]
  for label in ('short','long'):
   txt=json.load(open('/Volumes/NVM/Tensor64-Private/working/t64_superp1_console_'+label+'-a1/inputs.json'))['prompt']; reads=[0,0]
   @READ
   def read(_,off,dst,n):
    if n==512: reads[0]+=1
    reads[1]+=1;c.memmove(dst,blob[off:off+n],n);return 1
   cart=Cart();assert dll.visitor_cart_init(c.byref(cart),read,None,len(blob)); reads[:]=[0,0];c.c_uint.in_dll(dll,'pair_calls').value=0;out=(c.c_uint32*512)();raw=txt.encode(); n=dll.visitor_cart_encode_superbpe(c.byref(cart),raw,len(raw),out,512);assert list(out)[:n]==t.encode(txt,add_special_tokens=False).ids
   print(mode,label,len(raw),'pairs',c.c_uint.in_dll(dll,'pair_calls').value,'hash block reads',reads[0],'all reads',reads[1])
