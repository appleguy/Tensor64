import importlib.util, pathlib, tempfile, subprocess, struct
root=pathlib.Path(__file__).resolve().parents[3]
s=importlib.util.spec_from_file_location('conf',root/'benchmarks/n64/g3_champ16k_runtime_v1/configure_sol11.py'); m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.validate_extents(m.validate_extents([[10000, m.SECTORS]])) == [(10000, m.SECTORS)]
for invalid in ([], [[10000,1]], [[10000,2],[10001,m.SECTORS-2]], [[-1,m.SECTORS]]):
 try: m.validate_extents(invalid); raise AssertionError(invalid)
 except ValueError: pass
with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as t:
 p=pathlib.Path(t);h=p/'x5v6_engram_real.h';h.write_bytes((root/'benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h').read_bytes());m.configure(h,8192,[[1000000,2],[2000000,m.SECTORS-2]])
 # Table 0 row 0..11 maps into first 3 sectors (4 rows per sector).
 (p/'t.c').write_text('#include <assert.h>\n#include "x5v6_engram_real.h"\nint main(void){assert(x5r_lba(0,0,0)==1000000);assert(x5r_lba(0,4,0)==1000001);assert(x5r_lba(0,8,0)==2000000);assert(X5R_LAST_LBA==2000000+'+str(m.SECTORS-2)+'-1);}\n')
 subprocess.run(['cc','-std=c11','-I',str(p),'-I',str(root/'benchmarks/n64/heldout_x5_v6'),str(p/'t.c'),'-o',str(p/'t')],check=True);subprocess.run([str(p/'t')],check=True)
with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as t:
 p=pathlib.Path(t); h=p/'x5v6_engram_real.h'; h.write_bytes((root/'benchmarks/n64/heldout_x5_v6/x5v6_engram_real.h').read_bytes())
 g=dict(rows=[17]*4+[23]*4,slots=15,stride=34,exact_fp16=True)
 assert m.geometry_sectors(g)==16
 m.configure(h,8192,[[1000000,2],[2000000,14]],g)
 (p/'t.c').write_text(r'''#include <assert.h>
#include <stdio.h>
#include "x5v6_engram_real.h"
int main(void) {
  uint32_t ent=99;
  assert(X5R_ROWS_O2==17 && X5R_ROWS_O3==23 && X5R_PER_SECTOR==15);
  assert(x5r_lba(0,14,&ent)==1000000 && ent==14);
  assert(x5r_lba(0,15,&ent)==1000001 && ent==0);
  assert(x5r_lba(1,0,&ent)==2000000 && ent==0);
  for (unsigned i=0;i<65536;i++) { float f=g3_exact_fp16(i); uint32_t b; memcpy(&b,&f,4); putchar(b>>24);putchar(b>>16);putchar(b>>8);putchar(b); }
}''')
 for flag in ('0','1'):
  subprocess.run(['cc','-std=c11','-DX5V6_ENGRAM_ROWS12='+flag,'-I',str(p),'-I',str(root/'benchmarks/n64/heldout_x5_v6'),str(p/'t.c'),'-o',str(p/'t')],check=True)
  data=subprocess.check_output([str(p/'t')]); assert len(data)==65536*4
  for i in range(65536):
   if (i & 0x7c00)==0x7c00 and (i & 0x3ff): continue # NaN payload canonicalization is platform-specific
   expected=struct.pack('>f', struct.unpack('>e',i.to_bytes(2,'big'))[0])
   assert data[i*4:i*4+4]==expected, hex(i)
print('extent validation and boundary mapping PASS')
