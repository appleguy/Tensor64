"""Render saved greedy ID tapes through the original llama.cpp vocabulary. No model steps."""
from argparse import ArgumentParser
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from v6_packet_parity import HERE, MODEL, Q4, panel
from v6_packet_parity_free import validate
from visitor_review import affine
from weight_affine import LLAMA_PIN
from weight_pair import execute


DECODER = r'''
#include "llama.h"
#include <cstdio>
static void quiet(enum ggml_log_level, const char *, void *) {}
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    auto p = llama_model_default_params();
    p.vocab_only = true;
    p.n_gpu_layers = 0;
    auto *m = llama_model_load_from_file(argv[1], p);
    if (!m) return 3;
    const auto *v = llama_model_get_vocab(m);
    if (llama_vocab_n_tokens(v) != 32000) return 4;
    int id;
    while (std::scanf("%d", &id) == 1) {
        char bytes[256];
        if (id < 0 || id >= 32000) return 5;
        int size = id == 1 || id == 7 ? 0 : llama_token_to_piece(v,id,bytes,sizeof(bytes),0,true);
        if (size < 0 || size > int(sizeof(bytes))) return 6;
        std::printf("%d\t", id);
        for (int j=0; j<size; ++j) std::printf("%02x", unsigned((unsigned char)bytes[j]));
        std::putchar('\n');
    }
    llama_model_free(m);
    llama_backend_free();
}
'''


def vocabulary(ids):
    # The selected V8 swap changes twelve tensors only. The vocabulary is Q4_K_M's.
    q4=MODEL.with_name(MODEL.name.replace("Q8_0","Q4_K_M"))
    data="".join(str(i)+"\n" for i in sorted(ids))
    probe=("import os,subprocess\nfrom pathlib import Path\n"+inspect.getsource(execute)
           +f"\nq4=Path({str(q4)!r})\n"
           +f"assert subprocess.check_output(['zhash',q4],text=True).split()[0]=={Q4!r}\n"
           +f"assert subprocess.check_output(['git','-C',Path.home()/'llama.cpp','rev-parse','HEAD'],text=True).strip()=={LLAMA_PIN!r}\n"
           +f"print(execute({DECODER!r},[q4],{data!r},1),end='')\n")
    raw=subprocess.check_output(
        ["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"],
        input=probe,text=True)
    parts={int(key):bytes.fromhex(value) for key,value in
           (line.split("\t") for line in raw.splitlines())}
    if parts.keys()!=ids:
        raise ValueError("missing vocabulary results")
    return parts


def render(prompts,predictions,parts,lengths):
    lines=[]
    for name,prompt in prompts.items():
        ids=predictions[name]
        token_bytes=[parts[token] for token in ids]
        lines.extend(("PROMPT\t"+name+"\t"+",".join(map(str,prompt)),
                      "OUT\t"+name+"\t"+",".join(map(str,ids))+"\t"+b"".join(token_bytes).hex(),
                      "BYTES\t"+name+"\t"+"\t".join(str(len(b)) for b in token_bytes)))
    text="\n".join(lines)+"\n"
    rows=affine(SimpleNamespace(read_text=lambda:text))
    parsed=panel(text,lengths)
    for r in lengths:
        name=r["id"]
        if (parsed["R"+name]!=(tuple(prompts[name]),tuple(predictions[name]))
                or rows[name]["reasoning"]!=r["reasoning"]
                or rows[name]["stop"]!=(r["reason"]=="eos")):
            raise ValueError("token identity, reasoning or stop mismatch")
    return text


def run(broad,output,arms,verify=False):
    sys.path.insert(0,str(HERE.parents[2]))
    text=(broad/"v6.tsv").read_text()
    lengths=json.loads((broad/"lengths.json").read_text())["v6"]
    recorded=panel(text,lengths)
    prompts={k[1:]:x[0] for k,x in recorded.items()}
    if len(prompts)!=64:
        raise ValueError("incomplete Broad64")
    tapes={"reference":({k[1:]:x[1] for k,x in recorded.items()},lengths)}
    for arm in arms:
        prefix="" if arm=="packet" else arm+"-"
        records=json.loads((output/(prefix+"lengths.json")).read_text())["v6"]
        tape=(output/(prefix+"routes.tsv")).read_text()
        routes=validate(tape,records,prompts)
        tapes[arm]=({k:tuple(r.next_id for r in seq) for k,seq in routes.items()},records)
    parts=vocabulary({i for pred,_ in tapes.values() for ids in pred.values() for i in ids})
    for arm,(pred,records) in tapes.items():
        result=render(prompts,pred,parts,records)
        if arm=="reference":
            if sorted(result.splitlines())!=sorted(line for line in text.splitlines() if not line.startswith("STAT\t")):
                raise ValueError("recorded PC bytes differ")
        elif verify:
            if (output/(arm+".tsv")).read_text()!=result:
                raise ValueError("decoded tape changed")
        else:
            (output/(arm+".tsv")).write_text(result)
        print(arm,len(pred),sum(map(len,pred.values())))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("broad",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("arms",nargs="+",choices=("native","packet","body"))
    parser.add_argument("--verify",action="store_true",help="check saved bytes without writing")
    args=parser.parse_args()
    run(args.broad,args.output,args.arms,args.verify)

# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2
