#!/usr/bin/env python3
"""Research-only N64 big-endian *decoder* vocabulary packer.

This is not a tokenizer encoder, an N64 deployed ROM, or physical throughput.
It exports only student ID -> raw bytes with a compact u32 offset array.
The original full tokenizer JSONs remain private; binaries remain private.
"""
from __future__ import annotations
import argparse,hashlib,json,os,struct
from pathlib import Path
import geometry as g

HEADER_FMT=">4sIIIIII" # magic, version, ids, offsets, EOS, PAD, bytes
HEADER_LEN=struct.calcsize(HEADER_FMT)
MAGIC=b"T64V"
VERSION=1
EXPECTED_IDS=16384
EOS=0
PAD=1

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as file:
        for block in iter(lambda:file.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def pack(name,source,target):
    document=json.loads(Path(source).read_text(encoding="utf-8"))
    pieces=g.student_raw_pieces(document)
    mapping={i:raw for raw,i in pieces.items()}
    if set(mapping)!=set(range(2,EXPECTED_IDS)):
        raise ValueError("Not all ordinary student IDs source available")
    data=bytearray()
    offsets=[0]
    for i in range(EXPECTED_IDS):
        raw=mapping[i] if i>=2 else b""
        data.extend(raw)
        offsets.append(len(data))
    if len(data)>=1<<32:
        raise ValueError("Unexpected vocab >4 GiB")
    header=struct.pack(HEADER_FMT,MAGIC,VERSION,EXPECTED_IDS,
                       EXPECTED_IDS+1,EOS,PAD,len(data))
    payload=header+struct.pack(">"+str(len(offsets))+"I",*offsets)+data
    # A full readback with independent index/value validation.
    path=Path(target)
    with path.open("xb") as file:
        file.write(payload)
    original=path.read_bytes()
    if original!=payload or len(original)!=HEADER_LEN+4*(EXPECTED_IDS+1)+len(data):
        raise ValueError("Write-once ROM decoder artifact did not roundtrip")
    tup=struct.unpack(HEADER_FMT,original[:HEADER_LEN])
    if tup!=(MAGIC,VERSION,EXPECTED_IDS,EXPECTED_IDS+1,EOS,PAD,len(data)):
        raise ValueError("Big-endian ROM header invalid")
    offset_begin=HEADER_LEN
    payload_begin=HEADER_LEN+4*(EXPECTED_IDS+1)
    assert payload_begin+len(data)==len(original)
    index=struct.unpack(">"+str(EXPECTED_IDS+1)+"I",
                        original[offset_begin:payload_begin])
    if index[0]!=0 or index[-1]!=len(data):
        raise ValueError("Bad indexed raw-data endpoints")
    raw_payload=original[payload_begin:]
    for i in range(EXPECTED_IDS):
        val=raw_payload[index[i]:index[i+1]]
        if i<=1:
            if val:raise ValueError("EOS/PAD must have no raw ordinary bytes")
        elif val!=mapping[i]:
            raise ValueError("Student decoder ID-to-bytes readback changed")
    lengths=sorted(len(x) for x in mapping.values())
    return {
        "name":name,"private_rom_path":str(path),
        "rom_decoder_sha256":sha(path),
        "bytes_total":len(original),
        "bytes_header":HEADER_LEN,
        "bytes_offset_index":4*(EXPECTED_IDS+1),
        "bytes_raw_vocabulary":len(data),
        "max_raw_token_length":lengths[-1],
        "p99_raw_token_length":lengths[int(.99*len(lengths))],
        "average_raw_ordinary_token_length":round(len(data)/len(lengths),5),
        "little_endian":False,
        "mips_big_endian_index_validated":True,
        "input_encoder_included":False,
        "BPE_merge_algorithm_included":False,
        "student_weights_included":False,
    }
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("ROM output write-once")
    mf=json.loads(args.manifest.read_text(encoding="utf-8"))
    if (mf.get("schema")!="t64-private-research-students-rom-input-v1" or
        mf.get("current_student_model_weights_trained") is not False):
        raise ValueError("Not an untrained original student manifest")
    inputs=mf["students"]
    if len(inputs)!=9 or len(set(inputs))!=9:
        raise ValueError("Expected six active student + three Mellum challenger ROMs")
    for name,item in inputs.items():
        source=Path(item["path"])
        if sha(source)!=item["sha256"]:
            raise ValueError("Private original student tokenizer SHA changed: "+name)
    old=os.umask(0o077)
    try:
        args.output.mkdir(parents=True,mode=0o700,exist_ok=False)
    finally:os.umask(old)
    summary={"schema":"t64-ascii16k-be-decoder-lexicon-research-v1",
        "target":"Nintendo 64 MIPS R4300i big-endian data format only",
        "source_role":"PRIVATE_TOKENIZER_RESEARCH_NOT_STUDENT_MODEL_TRAIN",
        "physical_console_executed":False,
        "ROM_linked_to_N64_binary":False,
        "input_tokenizer_encoder_included":False,
        "student_embedding_head_trained":False,
        "models":{}}
    for name,item in inputs.items():
        file=args.output/(name+".be_vocab")
        rec=pack(name,item["path"],file)
        summary["models"][name]={k:v for k,v in rec.items() if k!="private_rom_path"}
        print("DECODER_ROM_OK",json.dumps({"name":name,
           "rom_bytes":rec["bytes_total"],
           "max_raw_piece":rec["max_raw_token_length"],
           "rom_sha256":rec["rom_decoder_sha256"]},sort_keys=True),flush=True)
    out=args.output/"SAFE_AGGREGATE.json"
    out.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("ROM_MANIFEST_OK",json.dumps({"models":len(inputs),"aggregate_sha256":sha(out)},sort_keys=True))
if __name__=="__main__":
    main()
