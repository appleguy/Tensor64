#!/usr/bin/env python3
"""Native 16K Ultra SFT corpus bridge for Tensor64's existing masked sampler.

Materializes a verified four-arm TRAIN-only pilot into the *actual*
DocumentMaskedSamplerV2 file layout. An independently SHA-checked, production-
fail-closed sampler adapter exposes x, y, left to native T64CSHybrid training.

This source is TRAIN ONLY, not a new eval split and not a training approval.
Never changes the existing train_t64cs pipeline or historical corpora.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

# Runtime verification and sampler integration must not require tokenizers.
# Only the offline creator imports the authoring and tokenizer packages.
ARMS=("direct","reason_8","reason_16","reason_30")
TOKENIZER_SHA="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
EOS_TOKEN="<|endoftext|>"
PAD_TOKEN="<|pad|>"
CONTEXT_LIMIT=256

SCHEMA="tensor64-ultra16k-native-sft-train-only-v1"
FAMILY="ultra"
TOKENS_FILE=f"train_{FAMILY}.bin"
MASK_FILE=f"train_{FAMILY}.assistant_mask.bin"
SPANS_FILE=f"train_{FAMILY}.doc_spans.jsonl"
TOK_FILE="tokenizer.json"
RECEIPT="native_manifest.json"


def sha_bytes(content:bytes)->str:
    return hashlib.sha256(content).hexdigest()


def sha_file(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as stream:
        for part in iter(lambda:stream.read(4<<20),b""):
            h.update(part)
    return h.hexdigest()


def _ensure_file(path:Path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("invalid native input file: "+str(path))
    return path


def generation_prefix_tokens(messages:list[dict],tokenizer)->list[int]:
    """Exactly reproduce training tokens through the LAST assistant role label.

    The model predicts the first answer token after this prefix. This function
    is part of the inference ABI: encoding the whole concatenated text with a
    different ByteLevel/BPE segmentation may not reproduce training IDs.
    """
    if not messages or messages[-1]["role"]!="assistant":
        raise ValueError("native generation prompt must end with assistant target")
    ids=[]
    for i,m in enumerate(messages):
        role=m["role"]
        if role not in ("user","assistant"):
            raise ValueError("unsupported role in native generation prompt")
        label="User: " if role=="user" else "Assistant: "
        ids.extend(tokenizer.encode(label,add_special_tokens=False).ids)
        if i<len(messages)-1:
            ids.extend(tokenizer.encode(m["content"]+"\n",add_special_tokens=False).ids)
    return ids


def prepare_native_arms(prepared:Path, tokenizer:Path, dest:Path)->dict[str,Any]:
    """Create immutable experiment roots, no eval/validation population."""
    from tokenizers import Tokenizer
    from compile_short_reasoning_reference_v1 import compile_arm
    from verify_short_reasoning_arms_v1 import check as verify_pairing, load as load_jsonl
    verified=verify_pairing(prepared,tokenizer)
    if not verified.get("passed"):
        raise ValueError("paired fixture failed validation")
    _ensure_file(tokenizer)
    if sha_file(tokenizer)!=TOKENIZER_SHA:
        raise ValueError("wrong production student tokenizer bytes")
    tok=Tokenizer.from_file(str(tokenizer))
    if tok.get_vocab_size()!=16384 or tok.token_to_id(EOS_TOKEN)!=0 or tok.token_to_id(PAD_TOKEN)!=1:
        raise ValueError("wrong native student vocab/EOS/PAD mapping")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("native output must not exist")
    dest.mkdir(parents=True, exist_ok=False)
    all_rows={}
    for arm in ARMS:
        rows=load_jsonl(prepared/(arm+".jsonl"))
        data,mask,spans=compile_arm(rows,tok,0)
        # DocumentMaskedSamplerV2's native span consumer looks for this
        # canonical field. Keep our independent count as well for auditing.
        ids=struct.unpack("<"+"H"*(len(data)//2),data)
        for source_row, span in zip(sorted(rows,key=lambda r:r["candidate_id"]),spans):
            span["assistant_target_tokens"] = span["supervised_tokens"]
            prefix=generation_prefix_tokens(source_row["messages"],tok)
            start=int(span["start"])
            final_role_start=int(span["role_segments"][-1]["content_start"])
            if ids[start:start+final_role_start] != tuple(prefix):
                raise ValueError("native inference prefix does not match training document tokens")
            span["inference_prefix_token_count"]=len(prefix)
            span["inference_prefix_ids_sha256"]=sha_bytes(
                struct.pack("<"+"H"*len(prefix),*prefix))
        if not spans:
            raise ValueError("empty native corpus arm")
        if len(data)!=len(mask)*2 or spans[-1]["end"]!=len(mask):
            raise ValueError("native token/mask/span mismatch")
        if any(int(row["role"]!="train") for row in spans):
            raise ValueError("non-train span")
        root=dest/arm
        root.mkdir(mode=0o700)
        file_data={
            TOKENS_FILE:data,
            MASK_FILE:mask,
            SPANS_FILE:("".join(json.dumps(row,sort_keys=True,ensure_ascii=False)+"\n"
                                for row in spans)).encode("utf8"),
            TOK_FILE:tokenizer.read_bytes(),
        }
        for name,body in file_data.items():
            with (root/name).open("xb") as f:
                f.write(body)
        record={
            "schema":SCHEMA,
            "role":"train", "source_split":"train",
            "dataset_mode":arm,
            "source_prepared_manifest_sha256":sha_file(prepared/"PREPARE_RECEIPT.json"),
            "source_verify_manifest_sha256":sha_file(prepared/"VERIFY_RECEIPT.json")
                if (prepared/"VERIFY_RECEIPT.json").exists() else None,
            "tokenizer_sha256":TOKENIZER_SHA,
            "vocab_size":16384, "eos_id":0, "pad_id":1,
            "serializer":"literal User/Assistant labels; role text encoded separately; assistant content+newline supervised; EOS=0 supervised at document end",
            "serializer_code":"compile_short_reasoning_reference_v1.serial_segments",
            "all_final_answers_preserved":True,
            "review_provenance":"existing source-summary review plus assistant-drafted rationale; no independent source verification",
            "training_ready":False,
            "external_eval_disjointness_certified":False,
            "native_student_optimizer_used":False,
            "native_sampler_integration_tested":False,
            "locked_eval_used":False,
            "files":{name:{"bytes":len(body),"sha256":sha_bytes(body)}
                     for name,body in file_data.items()},
            "records":len(spans), "token_count":len(mask),
            "masked_supervised_tokens":sum(mask),
            "masked_prompt_tokens":len(mask)-sum(mask),
            "source_groups":sorted({s["source_group"] for s in spans}),
            "max_document_tokens":max(s["end"]-s["start"] for s in spans),
        }
        (root/RECEIPT).write_text(json.dumps(record,sort_keys=True,indent=2)+"\n",
                                  encoding="utf8")
        all_rows[arm]={"record_count":len(spans),
                       "native_manifest_sha256":sha_file(root/RECEIPT),
                       "masked_supervised_tokens":sum(mask),
                       "token_count":len(mask)}
    out={"schema":"tensor64-ultra16k-native-four-arm-index-v1",
         "source_prepared_manifest_sha256":sha_file(prepared/"PREPARE_RECEIPT.json"),
         "tokenizer_sha256":TOKENIZER_SHA,
         "all_arms":all_rows, "training_ready":False}
    (dest/"NATIVE_ARMS_INDEX.json").write_text(json.dumps(out,sort_keys=True,indent=2)+"\n",
                                               encoding="utf8")
    return out


def verify_native_root(root:Path, expected_tokenizer_sha256:str=TOKENIZER_SHA,
                       expected_manifest_sha256:str|None=None)->dict:
    """Verify all bytes, masks, spans and EOS before opening the sampler."""
    root=Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("not a native corpus directory")
    receipt=_ensure_file(root/RECEIPT)
    if expected_manifest_sha256 and sha_file(receipt)!=expected_manifest_sha256:
        raise ValueError("native corpus manifest digest mismatch")
    j=json.loads(receipt.read_text(encoding="utf8"))
    if (j.get("schema")!=SCHEMA or j.get("role")!="train" or j.get("source_split")!="train" or
        j.get("vocab_size")!=16384 or j.get("tokenizer_sha256")!=expected_tokenizer_sha256 or
        j.get("eos_id")!=0 or j.get("pad_id")!=1 or
        j.get("training_ready") is not False or
        j.get("external_eval_disjointness_certified") is not False or
        j.get("locked_eval_used") is not False):
        raise ValueError("native source/role/approval/tokenizer contract mismatch")
    files=j.get("files")
    if set(files or {})!={TOKENS_FILE,MASK_FILE,SPANS_FILE,TOK_FILE}:
        raise ValueError("unexpected native file inventory")
    for name,expected in files.items():
        path=_ensure_file(root/name)
        if (path.stat().st_size!=expected["bytes"] or
            sha_file(path)!=expected["sha256"]):
            raise ValueError("native file hash or byte length changed: "+name)
    if sha_file(root/TOK_FILE)!=expected_tokenizer_sha256:
        raise ValueError("native tokenizer differs from selected Lightning 16K")
    data=(root/TOKENS_FILE).read_bytes()
    mask=(root/MASK_FILE).read_bytes()
    if len(data)!=2*len(mask) or len(data)%2:
        raise ValueError("native token/mask geometry mismatch")
    ids=struct.unpack("<"+"H"*len(mask),data)
    if any(v>=16384 for v in ids) or any(bit not in (0,1) for bit in mask):
        raise ValueError("invalid token ID or non-binary loss mask")
    spans=[json.loads(line) for line in (root/SPANS_FILE).read_text(encoding="utf8").splitlines() if line.strip()]
    if len(spans)!=j["records"] or not spans:
        raise ValueError("native span count mismatch")
    lo=0
    groups=set()
    for s in spans:
        hi=int(s["end"])
        if (s["start"]!=lo or hi<=lo or hi>len(ids) or hi-lo>CONTEXT_LIMIT or
            s.get("role")!="train" or s.get("source_group") in (None,"") or
            not isinstance(s.get("source_ids"),list) or not s["source_ids"]):
            raise ValueError("source span boundary/role/length mismatch")
        if ids[hi-1]!=0 or mask[hi-1]!=1:
            raise ValueError("native EOS missing or excluded from loss mask")
        if (int(s.get("supervised_tokens",-1))!=sum(mask[lo:hi]) or
            int(s.get("assistant_target_tokens",-1))!=sum(mask[lo:hi])):
            raise ValueError("native assistant mask disagree with span totals")
        details=s.get("role_segments")
        if not isinstance(details,list) or not details or details[-1]["role"]!="assistant":
            raise ValueError("missing native message span details")
        prefix_stop=int(details[-1]["content_start"])
        if prefix_stop!=s.get("inference_prefix_token_count") or not 0<prefix_stop<hi-lo:
            raise ValueError("native inference prefix length mismatch")
        prefix=ids[lo:lo+prefix_stop]
        if sha_bytes(struct.pack("<"+"H"*len(prefix),*prefix))!=s.get("inference_prefix_ids_sha256"):
            raise ValueError("native generation prefix token hash mismatch")
        role_cursor=lo
        for detail in details:
            a,b,c=[int(detail[x]) for x in ("start","content_start","end")]
            if (a!=role_cursor-lo or not a<=b<c<=hi-lo or
                detail["role"] not in ("user","assistant") or
                any(mask[lo+a:lo+b]) or
                (detail["role"]=="user" and any(mask[lo+b:lo+c])) or
                (detail["role"]=="assistant" and not all(mask[lo+b:lo+c]))):
                raise ValueError("native assistant mask/role boundary mismatch")
            role_cursor=lo+c
        if role_cursor!=hi-1:
            raise ValueError("message spans do not end immediately before EOS")
        groups.add(s["source_group"])
        lo=hi
    if lo!=len(ids) or groups!=set(j["source_groups"]):
        raise ValueError("native spans do not cover exact file/source groups")
    if (sum(mask)!=j["masked_supervised_tokens"] or
        len(mask)-sum(mask)!=j["masked_prompt_tokens"] or
        len(mask)!=j["token_count"]):
        raise ValueError("native mask totals mismatch")
    return {"verified":True, "native_manifest_sha256":sha_file(receipt),
            "tokenizer_sha256":expected_tokenizer_sha256,"records":len(spans),
            "token_count":len(mask),"assistant_loss_targets":sum(mask),
            "source_groups":sorted(groups),
            "training_ready":False}


class Ultra16kTrainSampler:
    """Actual DocumentMaskedSamplerV2 consumer. Smoke-only on unapproved data."""
    def __init__(self,root:Path,seq_len:int=64,seed:int=1996,
                 *,allow_unclean_smoke:bool=False):
        if not allow_unclean_smoke:
            raise PermissionError("UNCLEAN pilot cannot enter training without source/validation approval")
        self.proof=verify_native_root(root)
        from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2
        self.sampler=DocumentMaskedSamplerV2(
            Path(root), "train", seq_len, {FAMILY:1.0},
            eos_token_id=0, vocab_size=16384, seed=seed)
    def batch(self,batch_size:int,device,rank:int=0,world_size:int=1):
        x,y,left,n=self.sampler.batch(batch_size,device,rank,world_size)
        if n!=int((y!=-100).sum().item()):
            raise AssertionError("trainer target count does not match masked labels")
        return x,y,left
    def batch_with_count(self,batch_size:int,device,rank:int=0,world_size:int=1):
        x,y,left,n=self.sampler.batch(batch_size,device,rank,world_size)
        if n!=int((y!=-100).sum().item()):
            raise AssertionError("trainer target count does not match masked labels")
        return x,y,left,n
    def state(self):
        return self.sampler.rng.bit_generator.state
    def set_state(self,state):
        self.sampler.rng.bit_generator.state=state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d=prepare_native_arms(a.prepared,a.tokenizer,a.out)
    for arm in ARMS:
        verify_native_root(a.out/arm,expected_manifest_sha256=
                           d["all_arms"][arm]["native_manifest_sha256"])
    print(json.dumps({"native_compiled":True,
                      "arms":d["all_arms"],
                      "trainer_ready":False,
                      "provenance":"UNCLEAN TRAIN-only structural fixture"}))


if __name__=="__main__":
    main()
