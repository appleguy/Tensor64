from pathlib import Path
p=Path("dcx.py");s=p.read_text()
a="""    for op in request["ops"]:
        if set(op)-{"path","text","sha256","previous_sha256"}:"""
assert a in s
b="""    for op in request["ops"]:
        if op.get("op")=="run":
            task=op.get("task")
            recipes={
              "status":["git","status","--short","--branch"],
              "diff-check":["git","diff","--check"],
              "tests":["python3","-m","unittest","discover","-s",
                       "experiments/neural_life","-p","test_*.py","-q"],
            }
            if task not in recipes or set(op)!={"op","task"}:
                raise ValueError("Only predefined command recipes allowed")
            proc=subprocess.run(recipes[task],cwd=root,capture_output=True,
                                text=True,timeout=120)
            receipt.append({"run":task,"exit":proc.returncode,
                            "stdout":proc.stdout[-2000:],
                            "stderr":proc.stderr[-2000:]})
            if proc.returncode:raise RuntimeError("Recipe failed: "+task)
            continue
        if set(op)-{"op","path","text","sha256","previous_sha256"}:
"""
s=s.replace(a,b)
p.write_text(s)
print("Added fixed-verb command dispatch; no arbitrary shell execution")
