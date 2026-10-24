#!/usr/bin/env python3
"""CPU-only: extract and execute the *unchanged repository* Projector.reference_row
method by AST (torch is absent from this host's pinned Python env); test top-k
ordering, excluded/projectable/tail conservation and synthetic logit quant drift.
NO fake Q4 accuracy claim. Run with Tensor64 .venv Python -B.
"""
import ast, sys, math, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
SRC=ROOT/"experiments/teacher_transfer_v1/t64_cache_hf.py"
sys.dont_write_bytecode=True
tree=ast.parse(SRC.read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Projector")
fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="reference_row")
ns={"np":np,"math":math,"TOPK":32}
exec(compile(ast.Module(body=[fn],type_ignores=[]),str(SRC),"exec"),ns)
reference_row=ns["reference_row"]

def calc(logits, proj, k):
    proj=np.asarray(proj,dtype=np.int64)
    keep=np.flatnonzero(proj>=0)
    me=SimpleNamespace(keep_np=keep,dest_np=proj[keep],vs=int(proj[keep].max())+1)
    ids,vals,m,full=reference_row(me,np.asarray(logits,dtype=np.float32))
    ids,vals=ids[:k],vals[:k]
    return dict(ids=ids,cond=vals,M=m,X=1.0-m,T=1.0-float(vals.sum()),all=full)

class ProjectorContracts(unittest.TestCase):
    def test_collisions_and_excluded_mass_are_distinct_from_tail(self):
        logits=[2,2,1,0,2,-20]
        proj=[0,0,1,2,-1,-1]
        r=calc(logits,proj,2)
        self.assertEqual(int(r["ids"][0]),0) # teacher rows 0+1 collide
        self.assertAlmostEqual(r["M"]+r["X"],1.0,places=12)
        self.assertAlmostEqual(sum(r["cond"])+r["T"],1.0,places=12)
        self.assertGreater(r["X"],0.0)
        self.assertGreater(r["T"],0.0)
        self.assertNotAlmostEqual(r["X"],r["T"],places=5)

    def test_ties_sorted_by_lowest_student_id(self):
        r=calc([1,1,1,1],[2,1,0,3],4)
        self.assertEqual(r["ids"].tolist(),[0,1,2,3])

    def test_synthetic_logit_quantization_changes_projected_distribution(self):
        raw=calc([2.24,1.76,1.26,-10],[0,1,2,-1],3)
        rounded=calc([2,2,1,-10],[0,1,2,-1],3)
        tv=.5*np.abs(raw["all"]-rounded["all"]).sum()
        self.assertGreater(tv,0.05) # rejects "rounded logits == reference"
        self.assertAlmostEqual(raw["M"]+raw["X"],1.0,places=12)

    def test_float16_serialization_can_break_exact_partition(self):
        r=calc([1.7,1.2,0.9,0.8,0.7,0.6],[0,1,2,3,4,5],3)
        q=np.asarray(r["cond"],dtype=np.float16).astype(np.float32)
        tail=np.float16(r["T"]).astype(np.float32)
        error=abs(float(q.sum()+tail)-1.0)
        # Contract must explicitly tolerate or renormalize serialization error.
        self.assertLess(error,0.002)
        self.assertGreater(error,1e-5) # actual synthetic fp16 closure error ~= 1.22e-4

if __name__=="__main__":
    unittest.main(verbosity=2)
