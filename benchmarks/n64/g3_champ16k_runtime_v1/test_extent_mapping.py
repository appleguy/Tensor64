import importlib.util, pathlib, tempfile, subprocess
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
print('extent validation and boundary mapping PASS')
