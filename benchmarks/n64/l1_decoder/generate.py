"""Generate the typed R1 table and a device fixture from a sealed V3 image.
Addresses refer to the same logical bytes for host reads and physical SC64 DMA.
The fixture stores the exact rows of one trace. It never contains a full table.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from codesign.event_sim.l1_sc64 import layout, BASE, BANK


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cname(s):
    return s.upper().replace(".", "_").removesuffix("_WEIGHT")


def generate(co, tag, row, out, story=None, prompt_key=None):
    if not __debug__:
        raise RuntimeError("need validation enabled")
    root = co/"console"/"l1-decode-20261212"
    suffix = "" if story is None else f"-story{story}"
    if prompt_key is not None:
        if (story is None or not prompt_key or not prompt_key.isascii()
                or not prompt_key.replace("-", "").isalnum() or len(prompt_key) > 40):
            raise ValueError("invalid prompt key")
        suffix += "-" + prompt_key
    data = np.load(root/f"l1-oracle-{tag}-r{row}{suffix}-20261212.npz", allow_pickle=False)
    ident = json.loads(str(data["identity"]))
    assert ident.get("prompt_key") == prompt_key
    index_bytes = (co/"deployment"/f"l1-cart-v3-index-{tag}-20261212.json").read_bytes()
    ix = json.loads(index_bytes)
    boot = json.loads((co/"deployment"/f"l1-boot-v3-{tag}-20261212.json").read_bytes())
    raw = (co/"console"/"l1-boot-20261212"/f"l1-capsule-{tag}-20261212.bin").read_bytes()
    media = layout(boot)
    assert ident["index_sha"] == boot["index_sha256"] == digest(index_bytes)
    assert digest(raw[:boot["memory"]["guard_cart_start"]]) == ident["cart_sha"] == boot["cart_sha256"]
    assert ident["tag"] == tag and ident["row"] == row
    assert len(raw) == boot["memory"]["model_rom"]
    patch = ix["down_patch"]
    assert (patch["name"],patch["expert"],patch["offset"],patch["size"]) == ("core.2.down",13,640,1040)
    assert digest(raw[640:1680]) == patch["sha256"] and 1 <= patch["shift"] <= 23
    assert all(0 <= c < 512 for c in patch["columns"])
    t = boot["tensors"]
    spans = boot["memory"]["spans"]
    assert t["header"]["rdram"]+640+16 == boot["correction"]["pairs"]
    assert len(boot["transfers"]) == 33
    lines = ["/* Generated constants. Source index SHA256 "+digest(index_bytes)+" */"]
    put = lines.append
    for name in ("scratch","kv","bank0","bank1"):
        low, high = spans[name]
        put(f"#define L1_{name.upper()} {low}u")
        put(f"#define L1_{name.upper()}_BYTES {high-low}u")
    # The arena spans every address the decoder touches: from the first
    # scratch byte up to the top of the expert guard. It is derived from the
    # layout file, never hardcoded, so a larger core region can be declared.
    arena_low, arena_high = spans["scratch"][0], (spans["expert_guard"][1]+15)&~15
    assert arena_low == spans["runtime_ui"][1]
    assert spans["expert_guard"][1] <= arena_high <= spans["expert_guard"][1]+15
    assert arena_high <= 0x800000 and spans["kv"][1] == 2134016
    put(f"#define L1_ARENA_LOW {arena_low}u")
    put(f"#define L1_ARENA_HIGH {arena_high}u")
    assert all(spans[k][1]-spans[k][0] == BANK for k in ("bank0","bank1"))
    put(f"#define L1_PIVOT {media.pivot}u")
    put(f"#define L1_CART_BYTES {len(raw)}u")
    put(f"#define L1_BASE0 {BASE+media.offset(0,8)}u")
    put(f"#define L1_BASE1 {BASE+media.offset(media.pivot,8)}u")
    put(f"#define L1_CORRECTION {boot['correction']['pairs']}u")
    put(f"#define L1_SHIFT {patch['shift']}u")
    put(f"#define L1_A {patch['columns'][0]}u")
    put(f"#define L1_B {patch['columns'][1]}u")
    put("static const uint32_t cold[33][3] = {")
    for src, dst, n in boot["transfers"]:
        media.offset(src,n)
        assert n%8 == src%8 == dst%8 == 0 and dst+n<=0x800000
        put(f"    {{{src},{dst},{n}}},")
    put("};")
    enums, desc = [], []
    for name, v in sorted(t.items()):
        if name in ("guard","header"):
            continue
        e = ix["tensors"][name]
        assert name == e["name"]
        planes = e["planes"]
        r, c = (e["shape"]+[0])[:2]
        if e["kind"] == "w4":
            assert r%32 == 0 and c%64 == 0 and v["size"] == r//32*(c//64)*1032*planes
            assert (planes==1 and v["target"]!="routed") or (planes==29 and r==c==512 and v["target"]=="routed")
            for plane in range(planes):
                a = v["cart"]+plane*v["size"]//planes
                media.offset(a,v["size"]//planes)
                top = 0
                for p,start,count,addr,size in e["parts"]:
                    if p == plane:
                        assert start == top and addr == a and size == count//32*(c//64)*1032
                        a += size
                        top += count
                assert top == r
        else:
            assert e["kind"] in ("w8","f32be") and v["cart"]==e["physical"]
        if "rdram" in v:
            assert v["size"] <= spans[v["target"]][1] - v["rdram"] and v["rdram"]>=spans[v["target"]][0]
        else:
            assert v["target"] in ("routed","stream")
        enums.append("M_"+cname(name))
        desc.append(f"    {{{v['cart']},{v.get('rdram',0)},{r},{c},{planes}}},")
    assert len(enums) == len(set(enums)) == 93
    put("enum { "+", ".join(enums)+" };")
    put("static const l1_tensor tensors[] = {")
    lines.extend(desc)
    put("};")
    def table(name, prefixes, suffixes):
        put(f"static const uint8_t {name}[][{len(suffixes)}] = {{")
        for prefix in prefixes:
            ids = ["M_"+cname(prefix+"."+s) for s in suffixes]
            assert all(i in enums for i in ids)
            put("    {"+",".join(ids)+"},")
        put("};")
    core = [f"core.{i}" for i in range(5)]
    dense = [f"dense.{i}" for i in range(3)]
    table("attention_id", dense+core, ["attention."+k for k in "qkvo"])
    table("feed_id", [p+".ffn" for p in dense]+["wide"]+core, ["gate","up","down"])
    table("core_id", core, ["router","adapters.0.0","adapters.0.1","adapters.1.0","adapters.1.1"])
    put("#ifndef L1_NO_FIXTURE")
    def array(tp, name, a, fmt=str):
        vals = [fmt(v) for v in a.ravel()]
        put(f"static const {tp} {name}[{len(vals)}] = {{")
        for i in range(0,len(vals),16):
            put("    "+",".join(vals[i:i+16])+",")
        put("};")
    assert ident.get("seed") == story
    if story is None:
        array("uint16_t","tokens",data["ids"])
    else:
        prompt = data["prompt"]
        sample = data["sampled"]
        assert 0 < story < 2**32 and 1 <= len(prompt) < 128
        assert np.array_equal(prompt, data["ids"][:len(prompt)])
        assert sample.shape == (128,) and np.all(sample < 2048)
        assert np.array_equal(sample[:-1], data["ids"][1:])
        assert data["offsets"].shape == (2049,) and data["offsets"][0] == 0
        assert np.all(np.diff(data["offsets"].astype(int)) >= 0)
        assert int(data["offsets"][-1]) == len(data["pieces"]) < 65536
        assert data["noise"].shape == (2048,) and data["noise"].dtype == np.int16
        put(f"#define L1_STORY {story}u")
        put(f"#define L1_PREFIX {len(prompt)}u")
        array("uint16_t","story_prompt",prompt)
        array("int16_t","story_noise",data["noise"])
        array("uint16_t","story_offsets",data["offsets"])
        array("uint8_t","story_pieces",data["pieces"])
    array("uint8_t","fixture",data["rows"].astype(">f2").view("u1"))
    array("uint32_t","fixture_keys",data["keys"])
    array("uint8_t","expected_routes",data["routes"])
    array("uint32_t","expect_top",data["logits"].argmax(1))
    import zlib
    array("uint32_t","expect_crc",np.array([zlib.crc32(row.astype(">f4").tobytes()) for row in data["logits"]]))
    put("#endif")
    for k in ("sizes","salts","orders"):
        array("uint32_t","hash_"+k,data[k],lambda v:str(int(v))+"u")
    for k in ("cosine","sine"):
        array("float","rope_"+k,data[k],lambda v:float(v).hex()+"f")
    out.mkdir(parents=True,exist_ok=True)
    (out/"model.h").write_text("\n".join(lines)+"\n")
    # The decoder iterates expert indices increasingly. Hardware issues slot
    # zero first. Permute only the two complete trace records, never the
    # ranked routes or the model outputs. Every pair is checked independently.
    lengths = data["lengths"]
    records = np.split(data["trace"], np.cumsum(lengths.sum(axis=1))[:-1])
    routers = np.flatnonzero(lengths[:,1] == 29)
    assert len(routers) == 15 and len(records) == 305
    for r,(a,b) in zip(routers,data["routes"][0]):
        lo = int(r)+7
        assert np.all(lengths[lo:lo+6] == 512)
        if a>b:
            records[lo:lo+6] = records[lo+3:lo+6]+records[lo:lo+3]
    (out/"trace.bin").write_bytes(np.concatenate(records).astype("<f4").tobytes())
    for name in ("lengths","logits"):
        (out/(name+".bin")).write_bytes(data[name].tobytes())
    manifest = dict(schema="t64.l1.decode.1",image=media.describe(),capsule=digest(raw),
                    model=digest((out/"model.h").read_bytes()),source=ident,
                    arena={"low":arena_low,"high":arena_high},
                    routes=data["routes"].tolist(),valid_rows=data["present"].sum(1).tolist(),
                    c13=(data["routes"][:,2::5,:]==13).sum((1,2)).tolist(),
                    top=data["logits"].argmax(1).tolist(),
                    crc=[zlib.crc32(row.astype(">f4").tobytes()) for row in data["logits"]])
    if story is not None:
        # Host-side scorer inputs only. The ROM receives the manifest digest.
        manifest["sampled"] = sample.tolist()
        manifest["prompt"] = prompt.tolist()
        (out/"sampled.bin").write_bytes(sample.astype(">u2").tobytes())
    (out/"manifest.json").write_text(json.dumps(manifest,sort_keys=True)+"\n")
    h = digest((out/"manifest.json").read_bytes())
    (out/"identity.h").write_text(f'#define MANIFEST_SHA "{h}"\n#define CAPSULE_SHA "{digest(raw)}"\n')
    return {"source":ident,"capsule":digest(raw),"model":digest((out/"model.h").read_bytes()),
            "reference_vectors":len(data["lengths"]),"expected_mac_per_token":int(
                np.prod(data["lengths"].astype(np.int64),axis=1).sum())}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("co",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--tag",default="5b")
    p.add_argument("--row",type=int,default=335)
    p.add_argument("--story",type=int,metavar="SEED")
    p.add_argument("--prompt-key")
    a=p.parse_args()
    print(json.dumps(generate(a.co,a.tag,a.row,a.out,a.story,a.prompt_key),sort_keys=True))
