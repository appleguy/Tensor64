#!/usr/bin/env python3
"""Independent stdlib N64 big-endian ID-to-raw-byte decoder verifier.

This verifier deliberately does not import the packer or Tensor64 geometry.
Outputs only safe aggregate counts/hashes, no individual token strings.
"""
from __future__ import annotations
import argparse,hashlib,json,struct
from pathlib import Path

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def invert_bytelevel():
    bs=list(range(33,127))+list(range(161,173))+list(range(174,256))
    cs=bs[:]
    extras=[b for b in range(256) if b not in bs]
    for i,b in enumerate(extras):
        bs.append(b);cs.append(256+i)
    inverse={chr(c):b for b,c in zip(bs,cs)}
    assert len(inverse)==256 and set(inverse.values())==set(range(256))
    return inverse

def verify_one(rom,source,sha_expect):
    if sha(source)!=sha_expect:
        raise ValueError("Original full student source changed")
    d=json.loads(source.read_text(encoding="utf-8"))
    vocab=d["model"]["vocab"]
    reverse={int(idx):glyph for glyph,idx in vocab.items()}
    if len(reverse)!=16384 or set(reverse)!=set(range(16384)):
        raise ValueError("Original 16K indexed source absent")
    r=rom.read_bytes()
    if len(r)<28+4*16385:
        raise ValueError("Big-endian ROM index truncated")
    magic,version,vocab_count,index_count,eos,pad,length=struct.unpack(">4sIIIIII",r[:28])
    if (magic,version,vocab_count,index_count,eos,pad)!=(b"T64V",1,16384,16385,0,1):
        raise ValueError("Endian/header/ID layout mismatch")
    packed_index=r[28:28+4*index_count]
    offsets=struct.unpack(">"+str(index_count)+"I",packed_index)
    data=r[28+4*index_count:]
    if len(data)!=length or offsets[0]!=0 or offsets[-1]!=length:
        raise ValueError("Raw byte vector length drift")
    reverse_glyph=invert_bytelevel()
    len_max=0
    for i in range(16384):
        lo=offsets[i];hi=offsets[i+1]
        if hi<lo or hi>length:
            raise ValueError("Endian index monotonic failure")
        raw=data[lo:hi]
        if i<2:
            if raw:raise ValueError("EOS/PAD leaked ordinary data")
            continue
        expected=bytes(reverse_glyph[g] for g in reverse[i])
        if raw!=expected:
            raise ValueError("Independent ordinal byte decode mismatch")
        if len(expected)>len_max:len_max=len(expected)
        if len(expected)>1 and any(b>=128 for b in expected):
            raise ValueError("Decoded learned token violates ASCII only")
    return {"rom_sha256":sha(rom),"rom_bytes":len(r),
            "max_raw_piece_bytes":len_max,
            "ordinary_student_ids_verified":16382,
            "big_endian_header_and_offsets_verified":True,
            "compiled_runtime_encoder_included":False}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--roms",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():
        raise FileExistsError("Independent receipt is write-once")
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("schema")!="t64-private-research-students-rom-input-v1":
        raise ValueError("Unexpected private research input manifest")
    results={}
    for name,source in manifest["students"].items():
        rom=args.roms/(name+".be_vocab")
        results[name]=verify_one(rom,Path(source["path"]),source["sha256"])
        print("INDEPENDENT_BE_DECODER_OK",json.dumps({
            "name":name,"size_bytes":results[name]["rom_bytes"],
            "maximum_bytes":results[name]["max_raw_piece_bytes"]},sort_keys=True),flush=True)
    if len(results)!=9:raise ValueError("Not all six+three decoder vocabularies checked")
    receipt={"schema":"t64-independent-ascii16k-BE-decoder-v1",
        "research_scope":"SOURCE_ONLY_NO_N64_PHYSICAL_OR_MODEL_TRAIN",
        "binary_ordinal_byte_vectors_verified":9,
        "source_files_private":True,
        "original_student_weights_trained":False,
        "encoder_included":False,"N64_physical_executed":False,
        "per_student":results}
    args.output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("INDEPENDENT_N64_DECODER_ACCEPTED",json.dumps({
       "models_verified":len(results),"receipt_sha256":sha(args.output)},sort_keys=True))
if __name__=="__main__":main()
