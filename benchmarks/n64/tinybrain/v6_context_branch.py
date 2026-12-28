"""Host-only branch census of the frozen V6QX, V6KT and packet-body paths.

Count the actual calls to expf in the post-append attention reader. No
probe is inserted in a timed binary. Retain no input or generated IDs.
"""
from argparse import ArgumentParser
from collections import Counter
import inspect
import json
from pathlib import Path
import subprocess
import sys
from v6_packet_parity_body import HERE, body_reader, packet_encoder
from v6_packet_parity_free import compile_probe, wire

sys.path.insert(0,str(HERE.parents[2]))
VENV="/mnt/d/t64/lmeval-20261226/venv/bin/python"
LOG=r"""
#include <stdio.h>
static int branch_layer=-1;
static unsigned branch_terms, branch_skips, branch_zero, branch_far, branch_near;
static unsigned branch_reduce,branch_wide,branch_tiny;
static void branch_note(float z) {
    if (branch_layer<0) return;
    ++branch_terms;
    branch_skips += z < -80.f;
    branch_zero += z == 0.f;
    branch_near += z < 0.f && z > -0.00001f;
    branch_far += z < -0.69314718f && z >= -80.f;
    const union {float f; unsigned u;} magnitude = {.f=z};
    const unsigned bits=magnitude.u & 0x7fffffff;
    branch_tiny += bits < 0x34000000u;
    branch_reduce += z >= -80.f && bits >= 0x3eb17219u;
    branch_wide += z >= -80.f && bits >= 0x3f851592u;
}
static void branch_finish(int live) {
    fprintf(stderr,"ATTNCOST %d %d %u %u %u %u %u %u %u %u\n",branch_layer,live,branch_terms,
            branch_skips,branch_zero,branch_near,branch_far,branch_tiny,branch_reduce,branch_wide);
    branch_layer=-1;
    branch_terms=branch_skips=branch_zero=branch_near=branch_far=0;
    branch_tiny=branch_reduce=branch_wide=0;
}
"""


def once(s,key,replacement):
    if s.count(key)!=1:
        raise ValueError("missing exact hook "+key)
    return s.replace(key,replacement)


def observe(s, functions):
    at=s.index("static void softmax(")
    site="p[i] = z < -80.0f ? 0.0f : expf(z);"
    if s.count(site)!=functions:
        raise ValueError("unexpected softmax implementation")
    return (s[:at]+LOG+s[at:]).replace(site,"branch_note(z); "+site)


def native(s):
    s=body_reader(s)
    if "#define TB_ALL_PROMPT_ROWS" not in s:
        return s
    return once(observe(s,1),"attend(layer, i);",
                "branch_layer=layer; attend(layer, i); branch_finish(position+i+1);")


def fixture(kind):
    source,token={"qx":("v6_qkv_context","host"),"kt":("v6_attention_tiles","host.c")}[kind]
    s=subprocess.check_output([sys.executable,"-B","emit.py",token],cwd=HERE.parent/source,text=True)
    if kind=="qx":
        s=once(observe(s,2),"    if (control34) {","    branch_layer=3;\n    if (control34) {")
        return once(s,"    if (float_bad(q,q_ref,D)", "    branch_finish(live_rows);\n    if (float_bad(q,q_ref,D)")
    s=once(observe(s,1),"                read[arm](live);",
           """                if (fixture==0 && arms[arm]=='t') branch_layer=3;
                read[arm](live);
                if (branch_layer>=0) branch_finish(live);""")
    return s


def fixtures(programs):
    for arm,s in programs.items():
        fd=compile_probe(s)
        try:
            raw=subprocess.check_output([f"/proc/self/fd/{fd}"],pass_fds=(fd,),text=True)
            print(arm,raw.strip().splitlines()[-1],flush=True)
        finally:
            os.close(fd)


def run(code):
    p=subprocess.run(["fleet-ssh","flux",VENV,"-B","-"],input=code,text=True,
                     stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    errors=[x for x in p.stderr.splitlines() if not x.startswith("ATTNCOST ")]
    if p.returncode:
        raise RuntimeError("in-memory replay failed\n"+"\n".join(errors[:12]))
    rows=[]
    for x in p.stderr.splitlines():
        if x.startswith("ATTNCOST "):
            layer,live,n,skips,zero,near,far,tiny,reduce,wide=map(int,x.split()[1:])
            if (n!=12*live or not 0<=skips+zero+near+far<=n or zero<12
                    or not 0<=wide<=far<=reduce<=n-skips-tiny or tiny<zero):
                raise ValueError((layer,live,n,skips,zero,near,far))
            rows.append(dict(layer=layer,live=live,n=n,skip=skips,exp=n-skips,
                             zero=zero,near=near,far=far,tiny=tiny,reduce=reduce,wide=wide))
    return p.stdout.splitlines(), rows


def synthetic():
    code="import os,sys,subprocess\n"+inspect.getsource(compile_probe)+inspect.getsource(fixtures)
    code+=f"\nfixtures({{ 'kt':{fixture('kt')!r}, 'qx':{fixture('qx')!r} }})\n"
    host,rows=run(code)
    if len(rows)!=55 or len(host)!=2 or not all("ok=1" in h for h in host):
        raise ValueError(("wrong fixture coverage",len(rows),host[:2]))
    kt,qx=rows[:9],rows[9:]
    lengths=[4,16,32,34,34,48,64,65,96,127,128]
    if [r["live"] for r in kt]!=[4,8,16,32,64,65,96,127,128] or (
            [r["live"] for r in qx]!=(lengths+lengths[::-1])*2+[34,65]):
        raise ValueError("wrong live order")
    if any(r!=next(s for s in qx if s["live"]==r["live"]) for r in qx):
        raise ValueError("same fixture data yielded different softmax branches")
    return dict(host=host,kt=kt,qx=[r for i,r in enumerate(qx[:11]) if i!=4])


def real(folder):
    prompt=next(line.split("\t")[2] for line in (folder/"body.tsv").read_text().splitlines()
                if line.startswith("PROMPT\tb01\t"))
    inputs=list(map(int,prompt.split(",")))
    prior=[x for x in (folder/"body-routes.tsv").read_text().splitlines() if x.startswith("STEP\tb01\t")]
    lengths=next(row for row in json.loads((folder/"body-lengths.json").read_text())["v6"] if row["id"]=="b01")
    if len(inputs)!=lengths["prompt"] or len(prior)!=lengths["generated"]:
        raise ValueError("wrong b01 source")
    out,rows=run(wire({"b01":inputs},native,packet_encoder()))
    arm,results=json.loads(out[-1])
    if arm!="body" or len(results)!=1 or results[0][0]!=lengths or results[0][1].splitlines()!=prior:
        raise ValueError("IDs, stop, lengths or ordered keys changed")
    last=len(inputs)+len(prior)-1
    if Counter((r["live"],r["layer"]) for r in rows)!=Counter(
            (n,j) for n in range(1,last+1) for j in range(12)):
        raise ValueError("missing layer")
    def stats(subset):
        return {k:sum(row[k] for row in subset) for k in ("n","skip","exp","zero","near","far","tiny","reduce","wide")}
    decode=[r for r in rows if r["live"]>len(inputs)]
    prompt=[r for r in rows if r["live"]<=len(inputs) and (r["layer"]!=11 or r["live"]==len(inputs))]
    return dict(identical_route=True,prompt_count=len(inputs),generated_count=len(prior),
                prompt=stats(prompt),decode=stats(decode),
                by_layer=[stats([r for r in decode if r["layer"]==j]) for j in range(12)],
                l3=[r for r in decode if r["layer"]==3])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--body",type=Path)
    args=cli.parse_args()
    print(json.dumps(real(args.body) if args.body else synthetic(),indent=2))
