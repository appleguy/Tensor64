#!/usr/bin/env python3
"""SCO-396 fresh 16,384-ID English/ASCII student BPE with native controls.

Owner correction 2026-11-03: NO arbitrary UTF-8 fallback requirement. The new
candidate uses 98 actual ASCII bytes (printable 0x20..0x7e + HT/LF/CR),
student-owned BOS/EOS/EOT/PAD/roles/think controls, all other IDs learned
from original private English TRAIN assistant answers. Unsupported input
bytes fail closed, NEVER <unk> or lossy Unicode replacement.

Off-console builder and byte-exact candidate ABI. The physical N64's own
eventual input encoder/output decoder have only student vocab and controls,
NO original teacher tokenizer, maps or runtime translation weights.
This does not replace the six SHA-pinned historical ByteLevel students.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

WIDTH=16384
SPECIALS=("bos","eos","eot","pad","system","user","assistant","think_start","think_end")
SURFACES={name:f"<|t64_{name}|>" for name in SPECIALS}
IDS={name:i for i,name in enumerate(SPECIALS)}
ASCII_BYTES=frozenset(range(32,127))|frozenset((9,10,13))
BASE_COUNT=len(ASCII_BYTES)
LEARNED_COUNT=WIDTH-len(IDS)-BASE_COUNT
SOURCE_SHA="33047ee54a66c47bba9b574202de3a487f38eddf0e2227100c2bbd1414322c94"
MAX_RAW_TOKEN_LENGTH_PROFILE=48
ROLE_IDS={role:IDS[role] for role in ("system","user","assistant")}
TEST_STRINGS=(
    "The Nintendo 64 Expansion Pak added memory.",
    "Hello, visitor! I'm Ultra, the Nintendo 64.",
    "# Welcome\n- First point\n- Second point",
    "Use **bold** or [a link](https://example.org).",
    "<think>What comes next?</think> The answer is easy.",
    "if (x <= 10) { return x + 1; }",
    'The string is: {"status":"ok", "value":3}.',
    "<|im_start|>assistant\nGood morning!<|im_end|>",
    "A quiet line.\n\nAnother line.",
    "Tabs\tand CRLF\r\nstill use ordinary ASCII.",
    "1 + 2 = 3; 10 <= 20, of course.",
)

def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            d.update(chunk)
    return d.hexdigest()

def bytelevel_inverse():
    original=list(range(ord("!"),ord("~")+1))+list(range(161,173))+list(range(174,256))
    missing=[byte for byte in range(256) if byte not in original]
    inverse={chr(b):b for b in original}
    inverse.update({chr(256+i):byte for i,byte in enumerate(missing)})
    if len(inverse)!=256 or set(inverse.values())!=set(range(256)):
        raise AssertionError("Independent ByteLevel inverse not a permutation of bytes")
    return inverse

def require_ascii(text):
    if not isinstance(text,str):
        raise TypeError("Ordinary input is a Unicode Python string")
    bad=[(i,ord(c)) for i,c in enumerate(text) if ord(c) not in ASCII_BYTES]
    if bad:
        i,cp=bad[0]
        raise ValueError(f"Unsupported non-English/ASCII byte at char {i}: U+{cp:04X}")
    # Do not let the HF AddedToken fast path silently interpret user content
    # as native BOS/EOT/role/etc. Ordinary other control-looking strings
    # (e.g. <think>, <|im_start|>) are still allowed ASCII text.
    for name,surface in SURFACES.items():
        if surface in text:
            raise ValueError(f"Literal protected student-native control spelling in ordinary text: {name}")
    return text.encode("ascii",errors="strict")

def content_ids(tokenizer,text):
    require_ascii(text)
    ids=tokenizer.encode(text,add_special_tokens=False).ids
    if any((t<len(SPECIALS) or t>=WIDTH) for t in ids):
        raise RuntimeError("Original user text generated a native student special ID")
    return ids

def encode_dialogue(tokenizer,messages,ending=True):
    """Typed role controls: do NOT parse untrusted ordinary bytes as roles."""
    ids=[IDS["bos"]]
    if not isinstance(messages,list) or not messages:
        raise ValueError("At least one typed chat message required")
    for msg in messages:
        if not isinstance(msg,dict) or msg.get("role") not in ROLE_IDS:
            raise ValueError("Role must be system/user/assistant, never teacher token ID")
        role=msg["role"]
        ids.append(ROLE_IDS[role])
        if "thinking" in msg:
            if role!="assistant":
                raise ValueError("Only assistant may have thinking content")
            ids.append(IDS["think_start"])
            ids.extend(content_ids(tokenizer,msg["thinking"]))
            ids.append(IDS["think_end"])
        ids.extend(content_ids(tokenizer,msg.get("content","")))
        ids.append(IDS["eot"])
    if ending:
        ids.append(IDS["eos"])
    return ids

def decode_visible(ids,raw_tokens):
    if not isinstance(ids,(list,tuple)):
        raise TypeError("Student ID sequence required")
    output=bytearray()
    for t in ids:
        if type(t) is not int or not 0<=t<WIDTH:
            raise ValueError("Non-native student token ID")
        if t in IDS.values():
            continue
        b=raw_tokens[t]
        if not b or any(x not in ASCII_BYTES for x in b):
            raise RuntimeError("Forbidden UTF-8 fallback piece reached direct decoder")
        output.extend(b)
    return output.decode("ascii",errors="strict")

def bytepiece_table(data):
    model=data.get("model",{})
    vocab=model.get("vocab")
    if model.get("type")!="BPE" or not isinstance(vocab,dict):
        raise ValueError("New student tokenizer is not a native ByteLevel BPE")
    if len(vocab)!=WIDTH or len(set(vocab.values()))!=WIDTH:
        raise ValueError("Original final student output head must be exactly 16384")
    inverse=bytelevel_inverse()
    raw=[None]*WIDTH
    bases={}
    for name,i in IDS.items():
        if vocab.get(SURFACES[name])!=i:
            raise ValueError(f"Student native control ID {name} not pinned at {i}")
        raw[i]=b""
    for glyph,i in vocab.items():
        if type(i) is not int or not 0<=i<WIDTH:
            raise ValueError("Student output ID outside fixed16K head")
        if i in IDS.values():
            continue
        try:
            b=bytes(inverse[c] for c in glyph)
        except KeyError as e:
            raise ValueError("Student BPE ordinary piece not ByteLevel-encoded") from e
        if not b:
            raise ValueError("Empty student ordinary BPE piece")
        if any(c not in ASCII_BYTES for c in b):
            raise ValueError("New candidate allocated ordinary vocabulary to non-ASCII byte")
        if len(b)>MAX_RAW_TOKEN_LENGTH_PROFILE:
            raise ValueError("Chosen experimental maximum ordinary token length exceeded")
        if raw[i] is not None:
            raise ValueError("Duplicate final student native ID")
        raw[i]=b
        if len(b)==1:
            if b[0] in bases:
                raise ValueError("Duplicate single-byte ASCII fallback base")
            bases[b[0]]=i
    if any(x is None for x in raw) or set(bases)!=ASCII_BYTES:
        raise ValueError("Incomplete student IDs or required ASCII base coverage")
    return raw,bases

def write_decoder_be(path,raw):
    # All decode pieces are ASCII and special IDs intentionally decode empty.
    # Header: magic, version, vocab_count, specials_count, offset_count.
    # Then 16385 BE u32 offsets and contiguous native student token bytes.
    data=b"".join(raw)
    off=[0]
    for b in raw:
        off.append(off[-1]+len(b))
    if off[-1]!=len(data):
        raise AssertionError("Student direct decoder offsets wrong")
    header=struct.pack(">4sIIII",b"T64A",1,WIDTH,len(IDS),WIDTH+1)
    with path.open("xb") as f:
        f.write(header)
        f.write(struct.pack(">"+str(len(off))+"I",*off))
        f.write(data)
    return len(data)

def read_decoder_be(path):
    blob=path.read_bytes()
    if len(blob)<20+4*(WIDTH+1):
        raise ValueError("Student decoder ROM table truncated")
    magic,version,width,nsp,noff=struct.unpack(">4sIIII",blob[:20])
    if (magic,version,width,nsp,noff)!=(b"T64A",1,WIDTH,len(IDS),WIDTH+1):
        raise ValueError("Student decoder ROM ABI not accepted")
    off=list(struct.unpack(">"+str(noff)+"I",blob[20:20+4*noff]))
    payload=blob[20+4*noff:]
    if off[0]!=0 or off[-1]!=len(payload) or any(off[i]>off[i+1] for i in range(WIDTH)):
        raise ValueError("Student native direct decoder offset corruption")
    result=[payload[off[i]:off[i+1]] for i in range(WIDTH)]
    if any(result[i] for i in IDS.values()):
        raise ValueError("Student control IDs must not emit visible bytes")
    return result

def original_training_answers(source,counts):
    with source.open("r",encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            row=json.loads(line)
            msgs=row.get("messages")
            if not isinstance(msgs,list):
                raise ValueError("Not an original source-pinned dialogue")
            for msg in msgs:
                if msg.get("role")!="assistant":continue
                ans=msg.get("content")
                if not isinstance(ans,str):continue
                try:require_ascii(ans)
                except ValueError:
                    counts["excluded_outside_English_ASCII"]+=1
                    continue
                if len(ans)<2:continue
                counts["assistant_answers_kept"]+=1
                counts["raw_answer_ascii_bytes"]+=len(ans)
                yield ans

def build(args):
    if args.out.exists():
        raise FileExistsError("Write-once ASCII student candidate output exists")
    if sha(args.source)!=SOURCE_SHA:
        raise RuntimeError("Original source-pinned English TRAIN sample drift")
    from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
    inverse=bytelevel_inverse()
    glyph={v:k for k,v in inverse.items()}
    model=Tokenizer(models.BPE(unk_token=None))
    model.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    model.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(
        vocab_size=WIDTH,min_frequency=2,
        special_tokens=[SURFACES[n] for n in SPECIALS],
        initial_alphabet=[glyph[b] for b in sorted(ASCII_BYTES)],
        show_progress=False,max_token_length=MAX_RAW_TOKEN_LENGTH_PROFILE)
    counts=Counter()
    model.train_from_iterator(original_training_answers(args.source,counts),trainer=trainer)
    if model.get_vocab_size(with_added_tokens=True)!=WIDTH:
        raise RuntimeError(f"16K native ASCII BPE output head not completely allocated: {model.get_vocab_size(True)}")
    args.out.mkdir(parents=True,mode=0o700)
    tpath=args.out/"T64_STUDENT_ASCII_NATIVE16K_UNTRAINED.tokenizer.json"
    model.save(str(tpath))
    data=json.loads(tpath.read_text(encoding="utf-8"))
    raw,bases=bytepiece_table(data)
    fixtures={}
    for i,txt in enumerate(TEST_STRINGS):
        token_ids=content_ids(model,txt)
        if decode_visible(token_ids,raw)!=txt or model.decode(token_ids,skip_special_tokens=True)!=txt:
            raise RuntimeError("Source selected ASCII fallback or Markdown/think roundtrip failed")
        fixtures[str(i)]={"UTF8_input_bytes":len(txt.encode("ascii")),
                          "student_tokens":len(token_ids),
                          "exact_ASCII_bytes":True}
    sample_stat=Counter()
    for i,ans in enumerate(original_training_answers(args.source,sample_stat)):
        if i>=256:break
        ids=content_ids(model,ans)
        if decode_visible(ids,raw)!=ans:
            raise RuntimeError("Independent direct decode of original source answer differs")
    dialogue=[
        {"role":"system","content":"Keep answers short and in English."},
        {"role":"user","content":"Tell me what the RSP does."},
        {"role":"assistant","thinking":"The user asked about the Reality Signal Processor.",
         "content":"The RSP handles vector and graphics tasks."},
    ]
    typed=encode_dialogue(model,dialogue)
    if (typed[0]!=IDS["bos"] or typed[-1]!=IDS["eos"] or
        typed.count(IDS["eot"])!=3 or typed.count(IDS["think_start"])!=1 or
        typed.count(IDS["think_end"])!=1):
        raise RuntimeError("BOS/EOS/EOT/user/assistant/thinking segmentation changed")
    direct=args.out/"N64_STUDENT_ONLY_DIRECT_DECODER_BE.bin"
    count_bytes=write_decoder_be(direct,raw)
    if read_decoder_be(direct)!=raw:
        raise RuntimeError("Independent native BE decoder table roundtrip failed")
    manifest={
        "schema":"t64-sco396-ascii-English-native-student16K-v1",
        "owner_update":"2026-11-03: arbitrary UTF-8 fallback removed for NEW student candidates",
        "student_vocab_size":WIDTH,
        "student_special_ids":IDS,
        "student_control_token_surfaces":SURFACES,
        "control_semantics":{
            "bos":"begins a typed student conversation",
            "eos":"finishes a complete conversation",
            "eot":"ends one native student role turn, distinct from EOS",
            "pad":"training-only mask; must not be emitted",
            "system":"next ordinary content is system prompt",
            "user":"next ordinary content is user turn",
            "assistant":"next ordinary content is assistant turn",
            "think_start":"native student reasoning channel begins",
            "think_end":"native student reasoning channel ends",
        },
        "allowed_input_bytes":sorted(ASCII_BYTES),
        "allowed_input_description":"ASCII printable U+0020..U+007E plus HT, LF, CR",
        "invalid_input_behavior":"reject unsupported codepoints without replacement/unknown token",
        "arbitrary_UTF8_fallback_required":False,
        "non_ASCII_base_ids":0,
        "ASCII_byte_base_count":BASE_COUNT,
        "ASCII_raw_byte_to_native_ID":{str(b):bases[b] for b in sorted(bases)},
        "native_student_special_count":len(IDS),
        "native_student_ordinary_English_learned_count":LEARNED_COUNT,
        "N64_output_head_extra_rows":0,
        "N64_teacher_tokenizer_required":False,
        "N64_teacher_ID_map_required":False,
        "N64_teacher_projection_required":False,
        "N64_tokenizer_translation_weights":0,
        "native_student_input_encoder_not_physically_built":True,
        "English_UTF8_text_handling_contract":"unsupported non-ASCII rejected; historical old tokenizers unaffected",
        "source_role":"previous 3,370 original source-pinned private TRAIN candidates, assistant answers only",
        "source_original_sha256":SOURCE_SHA,
        "source_train_counts":dict(counts),
        "chosen_experimental_max_raw_token_bytes":MAX_RAW_TOKEN_LENGTH_PROFILE,
        "tokenizer_SHA256":sha(tpath),
        "decoder_BE_SHA256":sha(direct),
        "decoder_BE_bytes":direct.stat().st_size,
        "decoder_direct_payload_bytes":count_bytes,
        "sample_256_source_answer_roundtrips":min(sample_stat["assistant_answers_kept"],256),
        "synthetic_ascii_markdown_code_think_roundtrips":fixtures,
        "typed_message_control_smoke":{
            "native_control_ids":{n:typed.count(i) for n,i in IDS.items()},
            "student_token_count":len(typed),
            "literal_teacher_ID_semantic_inheritance":False,
        },
        "student_initial_embedding_or_head_trained":False,
        "student_model_generated_English_quality_verified":False,
        "physical_N64_input_encoder_verified":False,
        "preserve_original_6_source_specific_students":True,
    }
    with (args.out/"ASCII_STUDENT_CANDIDATE_AGGREGATE.json").open("x",encoding="utf-8") as f:
        json.dump(manifest,f,indent=2,sort_keys=True)
        f.write("\n")
    print("SCO396_ASCII_STUDENT16K_BUILT_AND_TESTED",json.dumps({
        "vocab":WIDTH,"controls":len(IDS),"ascii_bases":BASE_COUNT,
        "learned":LEARNED_COUNT,
        "answers":counts["assistant_answers_kept"],
        "input_domain":"English ASCII only, non-ASCII FAIL CLOSED",
        "tokenizer_SHA256":manifest["tokenizer_SHA256"],
        "decoder_BE_SHA256":manifest["decoder_BE_SHA256"],
        "decoder_bytes":manifest["decoder_BE_bytes"],
        "aggregate_SHA256":sha(args.out/"ASCII_STUDENT_CANDIDATE_AGGREGATE.json"),
    },sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    build(p.parse_args())
if __name__=="__main__":main()
