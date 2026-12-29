"""Use existing publisher masters for two RAM-only four-expert V8 comparisons."""
import argparse
import inspect
import json
from pathlib import Path
import subprocess

from active_experts import BLOB, MODEL, compile_probe, source
from export_v8 import IMAGE_BYTES, VALUES
from v6_packet_parity import READER, panel
from v8_decode import FLUX, controls, render, vocabulary
from weight_importance import F16_BLOB
from weight_pair import Q4

LIB = "/mnt/d/t64/home-migrated-20261216/audit-spark/build-sm86/bin/libggml-base.so"
LIB_PIN = "67810c1fc4196654f1c3edf1ca8794ce157a607234d9ba469f7ea299d8bd58ae"
TIED = "token_embd.weight"
DOWN = [f"blk.{i}.ffn_down_exps.weight" for i in (0, 3, 6, 9, 10, 11)]


def size(down):
    blocks = (32000 * 768 + int(down) * 6 * 24 * 768 * 512) // 256
    return IMAGE_BYTES - blocks * (210 - 144)


def build(down):
    code = (source("tinybrain.c", READER) + "\n#define initialized vocab_initialized\n"
            + source("vocab.c", READER) + "\n#undef initialized\n#define main original_main\n"
            + source("host.c", READER) + "\n#undef main\n")
    code = convert_reader(code, down)
    return "#define TB_V8\n#define TB_ALL_PROMPT_ROWS\n" + code + MAIN


def convert_reader(code, down):
    edits = [("TABLE_TYPE = Q6_K", "TABLE_TYPE = Q4_K"),
             ("tb_v8_decode_q6(buffer + 210 * i", "tb_v8_decode_q4(buffer + 144 * i")]
    if down:
        edits.append(("return layer < 9 && layer % 3 ? Q4_K : Q6_K;", "return Q4_K;"))
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError(old)
        code = code.replace(old, new)
    code = code.replace(f"#define TB_GGUF_BYTES {IMAGE_BYTES}u", f"#define TB_GGUF_BYTES {size(down)}u")
    return code


MAIN = r"""
_Static_assert(SELECTED == 4, "full routing required");
int main(int argc, char **argv) {
    int p, ids[128];
    if (argc!=2 || !(model=fopen(argv[1],"rb")) || tb_init(read_card)) return 1;
    if (scanf("%d",&p)!=1 || p<1 || p>=128) return 2;
    for (int i=0;i<p;++i) if (scanf("%d",&ids[i])!=1) return 3;
    bytes = transfer_bytes = 0;
    calls = transfers = 0;
    int token=0;
    for (int i=0; i<128-p; ++i) {
        token=i ? tb_step(token) : tb_prompt_step(ids,p);
        if (token<0 || position!=p+i) return 4;
        printf("%d %llu %llu\n",token,bytes,transfer_bytes);
        if (TB_IS_STOP(token)) break;
        bytes = transfer_bytes = 0;
    }
    return 0;
}
"""


def assemble(fd, sources, quant, down):
    """Write one generated GGUF into an anonymous descriptor, no disk image."""
    import numpy as np
    base, f16, q8 = sources
    header = bytearray(base.data[:base.data_offset])
    cursor = 0
    changed = set()
    required = {TIED, *(DOWN if down else [])}
    for tensor in base.tensors:
        key = tensor.name
        chosen = q8[key] if key in VALUES else tensor
        if tuple(chosen.shape) != tuple(tensor.shape):
            raise ValueError(key)
        kind = int(chosen.tensor_type)
        if key in VALUES:
            assert chosen.tensor_type.name == "Q8_0"
            changed.add(key)
        if key in required:
            master = f16[key]
            assert tensor.tensor_type.name == "Q6_K" and master.tensor_type.name == "F16"
            assert tuple(master.shape) == tuple(tensor.shape)
            values = np.ascontiguousarray(master.data, dtype=np.float32)
            assert values.size % 256 == 0 and np.isfinite(values).all()
            raw = np.empty(values.size // 256 * 144, dtype=np.uint8)
            quant(values.ctypes.data, raw.ctypes.data, values.size)
            kind = 12
            changed.add(key)
        else:
            raw = chosen.data
        at = tensor.field.offset + sum(a.nbytes for a in tensor.field.parts[:-2])
        assert struct.unpack_from("<IQ", header, at) == (int(tensor.tensor_type), tensor.data_offset-len(header))
        struct.pack_into("<IQ", header, at, kind, cursor)
        assert raw.nbytes % 32 == 0 and os.pwrite(fd, raw, len(header)+cursor) == raw.nbytes
        cursor += raw.nbytes
    assert changed == set(VALUES) | required and len(header)+cursor == size(down)
    assert os.pwrite(fd, header, 0) == len(header)


def run(programs, prompts):
    from concurrent.futures import ThreadPoolExecutor
    import ctypes as ct
    sys.path.insert(0, str(Path.home()/"llama.cpp/gguf-py"))
    from gguf import GGUFReader
    paths = [MODEL.with_name(MODEL.name.replace("Q8_0", name)) for name in ("Q4_K_M", "F16", "Q8_0")]
    for path, pin in zip([*paths, LIB], [Q4, F16_BLOB, BLOB, LIB_PIN]):
        if subprocess.check_output(["zhash", path], text=True).split()[0] != pin:
            raise ValueError("Input pin changed")
    base, f16, q8 = [GGUFReader(str(path)) for path in paths]
    sources = base, {t.name:t for t in f16.tensors}, {t.name:t for t in q8.tensors}
    quant = ct.CDLL(LIB).quantize_row_q4_K_ref
    quant.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int64)
    quant.restype = None
    for down, src in enumerate(programs):
        if src is None:
            continue
        fd = os.memfd_create("four-rank")
        exe = compile_probe(src)
        try:
            assemble(fd, sources, quant, down)
            def worker(item):
                key, ids = item
                text = " ".join(map(str, (len(ids), *ids))) + "\n"
                raw = subprocess.check_output([f"/proc/self/fd/{exe}", f"/proc/self/fd/{fd}"],
                                              input=text, text=True, pass_fds=(exe, fd))
                return [down, key, [list(map(int, line.split())) for line in raw.splitlines()]]
            with ThreadPoolExecutor(max_workers=4) as pool:
                for row in pool.map(worker, prompts.items()):
                    print(json.dumps(row), flush=True)
        finally:
            os.close(exe)
            os.close(fd)


def program(prompts, *, tied_reader=None, combined_reader=None):
    if combined_reader is not None:
        if tied_reader is not None:
            raise ValueError("Select only one custom reader")
        programs = [None, combined_reader]
    else:
        programs = [build(False), build(True)] if tied_reader is None else [tied_reader]
    constants = dict(IMAGE_BYTES=IMAGE_BYTES, LIB=LIB, LIB_PIN=LIB_PIN, VALUES=VALUES, TIED=TIED,
                     DOWN=DOWN, Q4=Q4, F16_BLOB=F16_BLOB, BLOB=BLOB)
    return ("import json,os,subprocess,sys,struct\nfrom pathlib import Path\n"
            + f"MODEL=Path({str(MODEL)!r})\n"
            + "\n".join(f"{k}={v!r}" for k,v in constants.items()) + "\n"
            + "\n".join(inspect.getsource(f) for f in (compile_probe, size, assemble, run))
            + f"\nrun({programs!r}, {prompts!r})\n")


def divergence(before, after):
    if before.keys() != after.keys():
        raise ValueError("Unequal panel")
    first, later, same = [], [], []
    for key, ids in before.items():
        other = after[key]
        (first if ids[0] != other[0] else later if ids != other else same).append(key)
    return dict(first=first, later=later, unchanged=same)


def finish(control, root):
    prompts, _ = controls(control)
    native = panel((control/"native.tsv").read_text(),
                   json.loads((control/"native-lengths.json").read_bytes())["v6"])
    ids = [{key[1:]: list(row[1]) for key, row in native.items()}, {}, {}]
    work = [{}, {}]
    for line in (root/"predictions.jsonl").read_text().splitlines():
        index, key, steps = json.loads(line)
        if index not in (0, 1) or key in work[index]:
            raise ValueError("Unexpected or repeated arm")
        tokens = [row[0] for row in steps]
        total = len(prompts[key]) + len(tokens)
        if (not tokens or total > 128 or not all(0 <= v < 32000 for v in tokens)
                or set(tokens[:-1]) & {1, 7} or (total < 128 and tokens[-1] not in (1, 7))):
            raise ValueError("Bad stop or length")
        ids[index+1][key] = tokens
        work[index][key] = dict(prefill_requested=steps[0][1], prefill_sector=steps[0][2],
                                decode_requested=sum(row[1] for row in steps[1:]),
                                decode_sector=sum(row[2] for row in steps[1:]))
    if any(d.keys() != prompts.keys() for d in ids):
        raise ValueError("Incomplete arm")
    parts = vocabulary({i for arm in ids[1:] for seq in arm.values() for i in seq})
    joint = {key: [None, ids[1][key], ids[2][key]] for key in prompts}
    for n, name in enumerate(("tied", "both")):
        (root / (name+".tsv")).write_text(render(prompts, joint, 3-n, parts))
    pairs = dict(tied=divergence(ids[0],ids[1]), both=divergence(ids[0],ids[2]),
                 incremental=divergence(ids[1],ids[2]))
    (root/"counts.json").write_text(json.dumps(dict(pairs=pairs, work=work),indent=2)+"\n")
    print({k: {field:len(v) for field,v in row.items()} for k,row in pairs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prompts, _ = controls(args.control)
    args.output.mkdir()
    with (args.output/"predictions.jsonl").open("x") as out:
        subprocess.run(FLUX, input=program(prompts), text=True, stdout=out, check=True)
    finish(args.control, args.output)


if __name__ == "__main__":
    main()
