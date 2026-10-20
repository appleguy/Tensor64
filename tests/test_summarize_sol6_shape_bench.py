import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('summ',Path(__file__).parents[1]/'scripts/summarize_sol6_shape_bench.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_parse_valid(tmp_path):
 lines=[]
 for r,c in m.SHAPES: lines.append(f'T64SHAPE,GEMV,variant=sol6,rows={r},cols={c},mismatch_rows=0,guards=1,mmac_med=120.000')
 lines.append('T64SHAPE,DONE,pass=1');p=tmp_path/'usb_log.txt';p.write_text('\n'.join(lines));v,d=m.parse(p);assert v=='sol6' and len(d)==6
def test_parse_fails_on_mismatch(tmp_path):
 lines=[f'T64SHAPE,GEMV,variant=sol5,rows={r},cols={c},mismatch_rows={int(i==0)},guards=1,mmac_med=120' for i,(r,c) in enumerate(m.SHAPES)]+['T64SHAPE,DONE,pass=1'];p=tmp_path/'usb_log.txt';p.write_text('\n'.join(lines))
 try:m.parse(p)
 except ValueError:pass
 else:assert False
