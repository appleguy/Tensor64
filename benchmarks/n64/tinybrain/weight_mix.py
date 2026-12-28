"""In-memory V6 GGUF hybrids. Read unchanged tensor bytes from the publisher's releases."""
import os
from pathlib import Path
import struct
import sys

# Each arm starts at Q4_K_M. Its tied embedding also projects to the vocabulary.
LAYOUTS = {
    "V8": {"attn_v":"Q8"},
    "O8": {"attn_output":"Q8"},
    "KV8": {"attn_k":"Q8","attn_v":"Q8"},
    "QVO8": {"attn_q":"Q8","attn_v":"Q8","attn_output":"Q8"},
    "KVO8": {"attn_k":"Q8","attn_v":"Q8","attn_output":"Q8"},
    "V16": {"attn_v":"F16"},
    "VO16": {"attn_v":"F16","attn_output":"F16"},
    "VO6": {"attn_v":"Q6","attn_output":"Q6"},
    "Att6": {"attn_":"Q6"},
    "QK8": {"attn_q":"Q8","attn_k":"Q8"},
    "VO8": {"attn_v":"Q8","attn_output":"Q8"},
    "Att8": {"attn_":"Q8"},
    "Att16": {"attn_":"F16"},
    "Table8": {"token_embd":"Q8"},
    "Table16": {"token_embd":"F16"},
    "Gate8": {"ffn_gate_exps":"Q8"},
    "Up8": {"ffn_up_exps":"Q8"},
    "Down8": {"ffn_down_exps":"Q8"},
    "Dense8": {"token_embd":"Q8","attn_":"Q8"},
    "Ends8": {"blk.0.ffn_":"Q8","blk.11.ffn_":"Q8"},
    "Ends16": {"blk.0.ffn_":"F16","blk.11.ffn_":"F16"},
}


def mixed_models(paths, names):
    sys.path.insert(0,str(Path.home()/"llama.cpp/gguf-py"))
    from gguf import GGUFReader
    readers={k:GGUFReader(str(paths[k])) for k in ("Q4","Q8","F16","Q6") if k in paths}
    tensors={k:{t.name:t for t in r.tensors} for k,r in readers.items()}
    ref=readers["Q4"]
    assert len(ref.tensors)==122 and ref.alignment==32
    for entries in tensors.values():
        assert entries.keys()==tensors["Q4"].keys()
    out={"Q8":paths["Q8"]}
    layouts,handles={},[]
    for name in names:
        if name in out: raise ValueError(name)
        if name in paths:
            out[name]=paths[name]
            continue
        rules=LAYOUTS[name]
        fd=os.memfd_create(name)
        handles.append(fd)
        header=bytearray(ref.data[:ref.data_offset])
        cursor=active=0
        swaps=[]
        for base in ref.tensors:
            key=base.name
            matches=[src for pat,src in rules.items() if pat in key and base.tensor_type.name!="F32"]
            assert len(matches)<=1
            src=matches[0] if matches else "Q4"
            t=tensors[src][key]
            assert t.n_elements==base.n_elements and tuple(t.shape[:len(base.shape)])==tuple(base.shape)
            assert all(d==1 for d in t.shape[len(base.shape):])
            if matches and t.tensor_type!=base.tensor_type: swaps.append(key)
            assert base.field.parts[-2].nbytes==4 and base.field.parts[-1].nbytes==8
            pos=base.field.offset+sum(a.nbytes for a in base.field.parts[:-2])
            assert struct.unpack_from("<IQ",header,pos)==(int(base.tensor_type),base.data_offset-ref.data_offset)
            struct.pack_into("<IQ",header,pos,int(t.tensor_type),cursor)
            r=readers[src]
            view=memoryview(r.data)[t.data_offset:t.data_offset+t.n_bytes]
            n=os.pwrite(fd,view,ref.data_offset+cursor)
            if n!=t.n_bytes or n%ref.alignment: raise ValueError(key)
            cursor+=n
            active+=n//6 if "_exps." in key else n
        if not swaps or os.pwrite(fd,header,0)!=len(header): raise ValueError(name)
        out[name]=Path("/proc/self/fd")/str(fd)
        layouts[name]=dict(override=rules,swaps=swaps,bytes=cursor+ref.data_offset,active_bytes=active)
    return out,layouts,handles
# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-dlq.12.45.21.6
