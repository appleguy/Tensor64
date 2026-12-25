import re,sys
if len(sys.argv)!=2:
    print('usage: scan_mul_erratum.py DIS'); raise SystemExit(2)
lines=open(sys.argv[1],errors='replace').read().splitlines()
insns=[]; cur='?'
for l in lines:
    m=re.match(r'^([0-9a-f]{8}) <([^>]+)>:',l)
    if m: cur=m.group(2); continue
    m=re.match(r'^\s*([0-9a-f]+):\s+[0-9a-f]+\s+(.*)$',l)
    if m:
        addr=int(m.group(1),16); text=m.group(2).strip()
        op=text.split()[0] if text else ''
        insns.append((addr,op,text,cur))
idx={a:i for i,(a,_,_,_) in enumerate(insns)}
MUL=re.compile(r'^(mul\.(s|d)|multu?|dmultu?)$')
BRANCH=re.compile(r'^(b|bal|beqz|bnez|beq|bne|blez|bgtz|bltz|bgez|bltzal|bgezal|beql|bnel|blezl|bgtzl|bltzl|bgezl|bltzall|bgezall|bc1f|bc1t|bc1fl|bc1tl)$')
JUMP=re.compile(r'^(j|jal)$')
muls=[i for i,(_,op,_,_) in enumerate(insns) if MUL.match(op)]
adj=[i for i in range(len(insns)-1) if MUL.match(insns[i][1]) and MUL.match(insns[i+1][1])]
print('file',sys.argv[1])
print('insns',len(insns),'mul_ops',len(muls),'adjacent_runs',len(adj))
for i in adj:
    print(' ADJ',hex(insns[i][0]),insns[i][3],insns[i][2],'||',insns[i+1][2])
ds=[];danger=[]
for i,(a,op,text,fn) in enumerate(insns):
    if i+1>=len(insns): continue
    if not MUL.match(insns[i+1][1]): continue
    if not (BRANCH.match(op) or JUMP.match(op)): continue
    m=re.search(r'<([0-9a-f]+)>',text)
    target=int(m.group(1),16) if m else None
    succs=[]
    if target is not None: succs.append(('target',target))
    if BRANCH.match(op): succs.append(('fall',insns[i+2][0] if i+2<len(insns) else None))
    ds.append((i,a,op,text,target))
    bad=[]
    for label,t in succs:
        if t is not None and t in idx:
            j=idx[t]
            if MUL.match(insns[j][1]): bad.append((label,hex(t),insns[j][2]))
    if bad: danger.append((i,a,insns[i][2],insns[i+1][2],bad))
print('delay_slot_mul_cases',len(ds),'dangerous_successors',len(danger))
for i,a,op,text,target in ds:
    print(' DS',hex(a),insns[i][3],text,'||',insns[i+1][2])
for d in danger:
    print(' DANGER',hex(d[1]),d[2],'||',d[3],d[4])
